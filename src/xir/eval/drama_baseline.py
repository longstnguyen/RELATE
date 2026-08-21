#!/usr/bin/env python
"""Exact released-checkpoint evaluation for facebook/drama-base.

DRAMA exposes custom ``encode_queries``/``encode_documents`` methods.  It must
not be evaluated through the generic AutoModel pooling path in baselines.py.
The document stream is merged into an exact top-k, avoiding a dense
``num_queries x num_documents`` score matrix while preserving exhaustive
retrieval over the fixed corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import torch

from xir.eval.miracl import evaluate, load_corpus, load_qrels, load_topics


MODEL = "facebook/drama-base"
REVISION = "7ef3558878de60517678f955e6e290c138650fe8"
PAPER_MAX_LEN = 512
MODEL_MAX_LEN = 8192
DEFAULT_DIM = 768


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_topk(
    old_scores: torch.Tensor,
    old_indices: torch.Tensor,
    block_scores: torch.Tensor,
    block_offset: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge one exhaustive score block into an exact per-query top-k."""
    nq, width = block_scores.shape
    block_indices = torch.arange(
        block_offset,
        block_offset + width,
        device=block_scores.device,
        dtype=torch.long,
    ).expand(nq, -1)
    candidates_s = torch.cat((old_scores, block_scores), dim=1)
    candidates_i = torch.cat((old_indices, block_indices), dim=1)
    keep = min(k, candidates_s.shape[1])
    new_scores, positions = candidates_s.topk(keep, dim=1)
    new_indices = candidates_i.gather(1, positions)
    return new_scores, new_indices


def choose_batch_size(
    lengths: list[int],
    start: int,
    max_batch_size: int,
    padded_token_budget: int,
    attention_budget: int,
) -> int:
    """Choose a safe dynamic batch without changing the model's length cap.

    Dense padding cost scales with ``batch * max_length`` and attention can
    scale with ``batch * max_length**2``.  A singleton is always permitted so
    that native-length outliers are evaluated rather than silently truncated.
    """
    limit = min(len(lengths), start + max_batch_size)
    best = 1
    maximum = lengths[start]
    for end in range(start + 1, limit + 1):
        maximum = max(maximum, lengths[end - 1])
        size = end - start
        if size > 1 and (
            size * maximum > padded_token_budget
            or size * maximum * maximum > attention_budget
        ):
            break
        best = size
    return best


def get_token_lengths(tokenizer, texts: list[str], chunk_size: int = 512) -> list[int]:
    lengths = []
    for start in range(0, len(texts), chunk_size):
        tokenized = tokenizer(
            texts[start : start + chunk_size],
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        lengths.extend(len(ids) for ids in tokenized["input_ids"])
    return lengths


@torch.inference_mode()
def encode_batches(model, tokenizer, items, kind, batch_size, max_len, dim):
    outputs = []
    fn = model.encode_queries if kind == "query" else model.encode_documents
    for start in range(0, len(items), batch_size):
        emb = fn(
            tokenizer,
            items[start : start + batch_size],
            max_seq_len=max_len,
            dim=dim,
            use_nested=False,
        )
        if not torch.isfinite(emb).all():
            raise RuntimeError(f"non-finite {kind} embeddings at offset {start}")
        norm_error = (emb.float().norm(dim=1) - 1).abs().max().item()
        if norm_error > 2e-4:
            raise RuntimeError(
                f"DRAMA official L2-normalization violated: {kind} "
                f"offset={start} max_error={norm_error}"
            )
        outputs.append(emb.float())
    return torch.cat(outputs, dim=0)


def atomic_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--lang", default="yo")
    parser.add_argument("--setting", choices=("mono", "clir"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump-run", required=True)
    parser.add_argument("--query-bs", type=int, default=32)
    parser.add_argument("--doc-bs", type=int, default=64)
    parser.add_argument("--padded-token-budget", type=int, default=8192)
    parser.add_argument("--attention-budget", type=int, default=8_000_000)
    parser.add_argument("--max-len", type=int, default=PAPER_MAX_LEN)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--topk", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("DRAMA official baseline requires CUDA")
    if args.max_len != PAPER_MAX_LEN or args.dim != DEFAULT_DIM:
        raise ValueError("DRAMA MIRACL paper row is locked to max_len=512, dim=768")

    from transformers import AutoModel, AutoTokenizer, __version__ as transformers_version

    if transformers_version != "4.45.0":
        raise RuntimeError(
            f"wrong DRAMA environment: transformers={transformers_version}, expected 4.45.0"
        )

    root = Path(args.data) / args.lang
    topics_path = root / "topics.tsv"
    qrels_path = root / "qrels.tsv"
    corpus_path = root / "corpus.jsonl"
    topics = load_topics(topics_path)
    qrels = load_qrels(qrels_path)
    docids, texts = load_corpus(corpus_path)
    topics = {qid: text for qid, text in topics.items() if qid in qrels}
    if set(topics) != set(qrels):
        raise RuntimeError(
            f"topic/qrels mismatch: topics={len(topics)} qrels={len(qrels)}"
        )
    if len(docids) != len(set(docids)):
        raise RuntimeError("duplicate document IDs in fixed evaluation corpus")

    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(
        MODEL,
        revision=REVISION,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).cuda().eval()
    if getattr(model, "query_prefix", None) != "Query: ":
        raise RuntimeError("pinned DRAMA query prefix drifted")
    if getattr(model, "max_seq_len", None) != MODEL_MAX_LEN:
        raise RuntimeError("pinned DRAMA native maximum length drifted")
    if getattr(model, "hidden_size", None) != DEFAULT_DIM:
        raise RuntimeError("pinned DRAMA embedding dimension drifted")

    qids = list(topics)
    query_vectors = encode_batches(
        model,
        tokenizer,
        [topics[qid] for qid in qids],
        "query",
        args.query_bs,
        args.max_len,
        args.dim,
    )
    top_scores = torch.empty((len(qids), 0), device="cuda", dtype=torch.float32)
    top_indices = torch.empty((len(qids), 0), device="cuda", dtype=torch.long)
    token_lengths = get_token_lengths(tokenizer, texts)
    if len(token_lengths) != len(texts):
        raise RuntimeError("DRAMA token-length preflight is incomplete")
    if max(token_lengths) > args.max_len:
        print(
            f"native truncation applies: longest={max(token_lengths)} cap={args.max_len}",
            flush=True,
        )
    start = 0
    next_progress = 5000
    while start < len(texts):
        batch_size = choose_batch_size(
            token_lengths,
            start,
            args.doc_bs,
            args.padded_token_budget,
            args.attention_budget,
        )
        document_vectors = encode_batches(
            model,
            tokenizer,
            texts[start : start + batch_size],
            "document",
            batch_size,
            args.max_len,
            args.dim,
        )
        scores = query_vectors @ document_vectors.T
        if not torch.isfinite(scores).all():
            raise RuntimeError(f"non-finite DRAMA scores at document offset {start}")
        top_scores, top_indices = merge_topk(
            top_scores, top_indices, scores, start, args.topk
        )
        start += batch_size
        if start >= next_progress:
            print(f"documents {start}/{len(texts)}", flush=True)
            next_progress += 5000

    ranked_indices = top_indices.cpu().tolist()
    run = {
        qid: [docids[index] for index in ranked_indices[row]]
        for row, qid in enumerate(qids)
    }
    if len(run) != len(qrels) or any(
        len(ranking) != min(args.topk, len(docids)) for ranking in run.values()
    ):
        raise RuntimeError("incomplete DRAMA exhaustive run")
    metrics = evaluate(run, qrels)

    import transformers

    result = {
        "tag": f"baseline_drama-base_official_api_len{args.max_len}_dim{args.dim}_{args.setting}",
        "head": "drama-base",
        "comparison_role": "released_native_resource_shift_context",
        "setting": args.setting,
        "lang": args.lang,
        "model": MODEL,
        "model_revision": REVISION,
        "remote_code_revision": REVISION,
        "source_repo": "facebookresearch/dpr-scale",
        "source_repo_revision": "97dfd8725b0a0e3290f94c31bb32de94497eb5f6",
        "source_paper": "10.18653/v1/2025.acl-long.1457",
        "license": "cc-by-nc-4.0",
        "embedding_protocol": "official_encode_queries_documents_mean_l2_ip",
        "length_protocol_source": "ACL-2025-paper-appendix-A.5-MIRACL",
        "query_prefix": "Query: ",
        "document_prefix": "",
        "max_length": args.max_len,
        "embedding_dimension": args.dim,
        "use_nested": False,
        "dtype": "float32",
        "topk": args.topk,
        "exhaustive_corpus": True,
        "query_batch_size": args.query_bs,
        "document_batch_size": args.doc_bs,
        "dynamic_batching": {
            "padded_token_budget": args.padded_token_budget,
            "attention_budget": args.attention_budget,
            "longest_untruncated_document": max(token_lengths),
        },
        "data": args.data,
        "data_sha256": {
            "topics": file_sha256(topics_path),
            "qrels": file_sha256(qrels_path),
            "corpus": file_sha256(corpus_path),
        },
        "n_documents": len(docids),
        "runtime_seconds": time.time() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        **metrics,
    }
    atomic_json(args.dump_run, run)
    atomic_json(args.out, result)
    print(
        f"RESULT nDCG@10={metrics['nDCG@10']:.6f} "
        f"R@100={metrics['R@100']:.6f} queries={metrics['n_queries']} "
        f"documents={len(docids)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
