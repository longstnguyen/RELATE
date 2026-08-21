#!/usr/bin/env python
"""Baselines tren MIRACL: raw Unicode BM25 va cac dense retriever co san.

BM25 la baseline PHAI danh bai — o ngon ngu low-resource no manh den kho chiu va
thuong ha guc dense model. Day la lexical floor tu hien thuc voi regex Unicode,
khong phai official Pyserini/Anserini analyzer pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from collections import Counter
from pathlib import Path

import torch

from xir.eval.miracl import evaluate, load_corpus, load_qrels, load_topics

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("baseline")

_TOKEN = re.compile(r"\w+", re.UNICODE)

# The pinned GTE/Snowflake remote implementations predate Transformers 5.
# Transformers 5 materializes their non-persistent RoPE buffers as empty
# tensors after checkpoint loading. If left untouched this produces either a
# CUDA index assert or all-NaN embeddings without a Python exception. Rebuild
# only the deterministic, non-checkpoint buffers from the pinned config.
_GTE_REMOTE_MODELS = {
    "Alibaba-NLP/gte-multilingual-base": {
        # config.json delegates code to Alibaba-NLP/new-impl. Pin that repo as
        # well; pinning only the model repo is insufficient provenance.
        "code_revision": "40ced75c3017eb27626c9d4ea981bde21a2662f4",
    },
    "Snowflake/snowflake-arctic-embed-m-v2.0": {"code_revision": None},
}


def _repair_remote_gte_buffers(model: torch.nn.Module) -> None:
    emb = model.embeddings
    dev = next(model.parameters()).device
    emb.register_buffer(
        "position_ids",
        torch.arange(model.config.max_position_embeddings, device=dev),
        persistent=False,
    )
    rot = emb.rotary_emb
    inv_freq = 1.0 / (
        rot.base
        ** (torch.arange(0, rot.dim, 2, device=dev, dtype=torch.float32) / rot.dim)
    )
    rot.register_buffer("inv_freq", inv_freq, persistent=False)
    rot._set_cos_sin_cache(
        seq_len=rot.max_seq_len_cached, device=dev, dtype=torch.float32
    )
    buffers = [emb.position_ids, rot.inv_freq, rot.cos_cached, rot.sin_cached]
    if emb.position_ids[:8].tolist() != list(range(8)) or not all(
        torch.isfinite(x).all().item() for x in buffers[1:]
    ):
        raise RuntimeError("GTE compatibility buffer rebuild failed")


def tokenize(s: str) -> list[str]:
    return _TOKEN.findall(s.lower())


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 0.9, b: float = 0.4):
        # k1=0.9, b=0.4 match numeric settings commonly used with Anserini on
        # MIRACL, but tokenization here remains the custom Unicode regex above.
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.len = [len(d) for d in docs]
        self.avgdl = sum(self.len) / max(self.N, 1)
        self.tf: list[Counter] = [Counter(d) for d in docs]
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        self.idf = {
            w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()
        }
        self.inv: dict[str, list[int]] = {}
        for i, t in enumerate(self.tf):
            for w in t:
                self.inv.setdefault(w, []).append(i)

    def search(self, query: list[str], topk: int = 100) -> list[int]:
        scores: dict[int, float] = {}
        for w in query:
            if w not in self.idf:
                continue
            idf = self.idf[w]
            for i in self.inv[w]:
                f = self.tf[i][w]
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
                scores[i] = scores.get(i, 0.0) + idf * f * (self.k1 + 1) / denom
        return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:topk]]


def run_bm25(topics, qrels, docids, texts) -> dict:
    t0 = time.time()
    bm = BM25([tokenize(t) for t in texts])
    logger.info("  index xong sau %.1fs", time.time() - t0)
    run = {q: [docids[i] for i in bm.search(tokenize(t))] for q, t in topics.items()}
    return evaluate(run, qrels)


@torch.no_grad()
def run_dense(model_name, topics, qrels, docids, texts, bs=64, max_len=192,
              q_prefix="", d_prefix="", pooling="mean", normalize=True,
              revision=None, trust_remote_code=False,
              padding_side=None) -> dict:
    from transformers import AutoModel, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gte_compat = _GTE_REMOTE_MODELS.get(model_name)
    code_revision = gte_compat.get("code_revision") if gte_compat else None
    tok = AutoTokenizer.from_pretrained(
        model_name, revision=revision, code_revision=code_revision,
        trust_remote_code=trust_remote_code
    )
    if padding_side is not None:
        # Decoder embedding recipes can depend on which position contains the
        # pooled token. Qwen3's official Transformers example requires left
        # padding, so do not rely on the tokenizer's version-dependent default.
        tok.padding_side = padding_side
    model_kwargs = {}
    if gte_compat:
        # Avoid an optional xformers dependency and use H200-stable bf16.
        model_kwargs["use_memory_efficient_attention"] = False
    model = AutoModel.from_pretrained(
        model_name,
        revision=revision,
        code_revision=code_revision,
        trust_remote_code=trust_remote_code,
        dtype=(
            torch.bfloat16 if gte_compat and dev.type == "cuda"
            else torch.float16 if dev.type == "cuda"
            else torch.float32
        ),
        **model_kwargs,
    ).to(dev).eval()
    if gte_compat:
        _repair_remote_gte_buffers(model)
    labse_dense = None
    if pooling == "labse":
        # Sentence-Transformers LaBSE = CLS pooling -> Dense(tanh) -> L2 norm.
        # AutoModel alone chi nap transformer; bo Dense layer cho ra baseline sai.
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        state = load_file(
            hf_hub_download(
                model_name, "2_Dense/model.safetensors", revision=revision
            )
        )
        labse_dense = torch.nn.Linear(
            state["linear.weight"].shape[1],
            state["linear.weight"].shape[0],
        ).to(device=dev, dtype=torch.float16)
        labse_dense.load_state_dict(
            {"weight": state["linear.weight"], "bias": state["linear.bias"]}
        )
        labse_dense.eval()

    def enc(items, prefix):
        out = []
        for i in range(0, len(items), bs):
            b = [prefix + x for x in items[i : i + bs]]
            e = tok(b, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            h = model(**e).last_hidden_state
            if not torch.isfinite(h).all():
                raise RuntimeError(
                    f"non-finite hidden states: model={model_name} batch_start={i}"
                )
            if pooling == "mean":
                m = e["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            elif pooling == "cls":
                v = h[:, 0]
            elif pooling == "labse":
                v = torch.tanh(labse_dense(h[:, 0]))
            elif pooling == "last":
                # Qwen3-Embedding dung last non-padding token. Cong thuc nay
                # dung cho ca left padding va right padding.
                last = e["attention_mask"].size(1) - 1 - torch.flip(
                    e["attention_mask"], dims=[1]
                ).argmax(dim=1)
                v = h[torch.arange(h.size(0), device=dev), last]
            else:
                raise ValueError(f"pooling khong ho tro: {pooling}")
            if normalize:
                v = torch.nn.functional.normalize(v, dim=-1)
            out.append(v.cpu())
            if i and i % (bs * 200) == 0:
                logger.info("    %d/%d", i, len(items))
        return torch.cat(out)

    qids = list(topics)
    qv = enc([topics[q] for q in qids], q_prefix)
    dv = enc(texts, d_prefix)
    sims = []
    for i in range(0, dv.size(0), 4096):
        sims.append((qv.to(dev).float() @ dv[i : i + 4096].to(dev).float().t()).cpu())
    s = torch.cat(sims, dim=1)
    idx = s.topk(min(100, s.size(1)), dim=1).indices
    run = {q: [docids[j] for j in idx[i].tolist()] for i, q in enumerate(qids)}
    return evaluate(run, qrels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="yo")
    ap.add_argument("--data", default="data/raw/miracl")
    ap.add_argument("--queries-file", default=None)
    ap.add_argument("--setting", default="mono")
    ap.add_argument("--which", nargs="*", default=["bm25", "me5", "bge-m3"])
    ap.add_argument("--out", default="runs/eval_results.jsonl")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument(
        "--official-native-length",
        action="store_true",
        help="use each external model's official maximum rather than the 192-token matched table",
    )
    a = ap.parse_args()

    root = Path(a.data) / a.lang
    topics = load_topics(a.queries_file or (root / "topics.tsv"))
    qrels = load_qrels(root / "qrels.tsv")
    docids, texts = load_corpus(root / "corpus.jsonl")
    topics = {q: t for q, t in topics.items() if q in qrels}
    logger.info("%s: %d queries, %d passages", a.lang, len(topics), len(docids))

    specs = {
        # name, revision, kind, query prefix, doc prefix, pooling, max length,
        # normalize, trust_remote_code. Protocols follow the official model
        # cards and all model revisions are immutable commits.
        "bm25": ("raw Unicode BM25 (custom)", None, None, "", "", None, None, None, False),
        "me5": ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a", "dense", "query: ", "passage: ", "mean", 192, True, False),
        "bge-m3": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "dense", "", "", "cls", 192, True, False),
        "labse": ("sentence-transformers/LaBSE", "836121a0533e5664b21c7aacc5d22951f2b8b25b", "dense", "", "", "labse", 256, True, False),
        # Multilingual Contriever da fine-tune tren MS MARCO. Model card yeu cau
        # mean pooling; run_dense dung dung cong thuc do.
        "mcontriever": ("facebook/mcontriever-msmarco", "9ff6abed2c2fdf32bbbd8b4e98fb10160e317375", "dense", "", "", "mean", 192, True, False),
        # Official CIRAL/MIRACL mDPR checkpoint: tied multilingual BERT encoder
        # pre-fine-tuned on MS MARCO, then all Mr.TyDi train languages. DPR uses
        # raw CLS vectors with inner product (no L2 normalization).
        "mdpr": ("castorini/mdpr-tied-pft-msmarco-ft-all", "069bd47a1eca53cc0aac45ae0c8e899d26bd50fa", "dense", "", "", "cls", 256, False, False),
        "gte-multilingual": ("Alibaba-NLP/gte-multilingual-base", "9bbca17d9273fd0d03d5725c7a4b0f6b45142062", "dense", "", "", "cls", 192, True, True),
        "snowflake-arctic-m-v2": ("Snowflake/snowflake-arctic-embed-m-v2.0", "95c2741480856aa9666782eb4afe11959938017f", "dense", "query: ", "", "cls", 192, True, True),
        # Scale-matched external context. E5-large-instruct is initialized from
        # XLM-R-large. Its official recipe instructs queries, leaves documents
        # unprefixed, mean-pools and L2-normalizes.
        "me5-large-instruct": ("intfloat/multilingual-e5-large-instruct", "274baa43b0e13e37fafa6428dbc7938e62e5c439", "dense", "__E5_TASK__", "", "mean", 192, True, False),
        # Exact official Qwen template is
        # f"Instruct: {task}\nQuery:{query}". There is no space before Query
        # and no inserted space after the colon. The source audit found a
        # regression to "\n Query:"; already-saved Qwen rows record the correct
        # prefix, so the fix prevents future drift rather than invalidating
        # those historical artifacts.
        "qwen3-embed-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "dense", "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", "", "last", 192, True, False),
        "qwen3-embed-8b": ("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", "dense", "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", "", "last", 192, True, False),
    }
    native_max_lengths = {
        "me5": 512,
        "me5-large-instruct": 512,
        "bge-m3": 8192,
        "mcontriever": 512,
        "gte-multilingual": 8192,
        "snowflake-arctic-m-v2": 8192,
        "qwen3-embed-0.6b": 8192,
        "qwen3-embed-8b": 8192,
    }
    failures = []
    for key in a.which:
        if key not in specs:
            logger.error("baseline khong biet: %s", key)
            failures.append(key)
            continue
        name, revision, kind, qp, dp, pooling, max_len, normalize, trust_remote_code = specs[key]
        if a.official_native_length and key in native_max_lengths:
            max_len = native_max_lengths[key]
        if qp == "__E5_TASK__":
            # E5's official evaluation utilities use a MIRACL-specific
            # Wikipedia instruction. CIRAL is English-query web retrieval, so
            # use the official MS MARCO-style web-search instruction there.
            task = (
                "Given a question, retrieve Wikipedia passages that answer the question"
                if "miracl" in Path(a.data).name.lower()
                else "Given a web search query, retrieve relevant passages that answer the query"
            )
            qp = f"Instruct: {task}\nQuery: "
        padding_side = "left" if pooling == "last" else None
        logger.info("=== %s (%s) ===", key, name)
        try:
            m = run_bm25(topics, qrels, docids, texts) if kind is None else run_dense(
                name, topics, qrels, docids, texts, q_prefix=qp, d_prefix=dp,
                pooling=pooling, max_len=max_len, normalize=normalize,
                revision=revision, trust_remote_code=trust_remote_code, bs=a.bs,
                padding_side=padding_side,
            )
        except Exception as e:
            logger.error("  THAT BAI: %s: %s", type(e).__name__, str(e)[:200])
            failures.append(key)
            continue
        protocol = (
            "bm25"
            if kind is None
            else f"{pooling}_pool_len{max_len}_{'l2' if normalize else 'raw_ip'}"
        )
        if key.startswith("qwen3-embed"):
            protocol += "_official_prompt_v2"
        if a.official_native_length and kind is not None:
            protocol += "_official_native"
        runtime_compat = (
            "transformers5_rebuild_nonpersistent_rope_buffers_bf16"
            if name in _GTE_REMOTE_MODELS else None
        )
        rec = {"tag": f"baseline_{key}_{protocol}_{a.setting}", "head": key,
               "setting": a.setting, "lang": a.lang, "model": name,
               "model_revision": revision,
               "data": a.data, "queries_file": a.queries_file,
               "embedding_protocol": protocol,
               "query_prefix": qp, "document_prefix": dp,
               "tokenizer_padding_side": padding_side,
               "official_native_length": a.official_native_length,
               "batch_size": a.bs, "trust_remote_code": trust_remote_code,
               "runtime_compat": runtime_compat, **m}
        logger.info("KET QUA %s: nDCG@10=%.4f R@100=%.4f", key, m["nDCG@10"], m["R@100"])
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with Path(a.out).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if failures:
        raise SystemExit("baseline that bai/khong biet: " + ", ".join(failures))


if __name__ == "__main__":
    main()
