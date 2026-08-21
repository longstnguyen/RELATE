#!/usr/bin/env python
"""Eval retrieval tren MIRACL, ho tro toan bo ma tran ablation.

Cac truc:
  --doc-lang / --query-lang : module ngon ngu dung cho tung phia.
      Day chinh la thi nghiem "swap" cua Yang et al.:
        doc=en_XX  -> KHONG swap (ho thay day lai la cau hinh tot nhat)
        doc=yo_NG  -> CO swap (cong thuc MAD-X; ho thay sap 46%)
  --bundle        : nap language module da train (mlm / align / align_to_ret)
  --setting mono  : query tieng Yoruba  (MIRACL goc)
           clir   : query tieng Anh     (Gap D — hai phia dung hai module khac nhau)

Vi du:
  # cong thuc MAD-X + module MLM  -> ky vong sap
  python -m xir.eval.run_eval --retriever runs/ret_colbert/retriever_last.pt \\
      --bundle runs/lang_mlm/bundle_last.pt --doc-lang yo_NG --query-lang yo_NG
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from xir.eval.artifacts import upsert_jsonl_by_tag
from xir.eval.miracl import evaluate, load_corpus, load_qrels, load_topics
from xir.langs import SOURCE_LANG, TARGET_LANG
from xir.modeling import xmod_lang as X
from xir.modeling.retriever import XmodRetriever
from xir.modeling.xlmr_retriever import XlmrRetriever

logger = logging.getLogger("eval")


def write_json_atomic(path: str | Path, value) -> None:
    """Publish a run only after its complete JSON is durable.

    Statistical workers must never observe a missing/partial replacement while
    an evaluator is writing.  A PID-specific sibling also avoids collisions if
    a duplicate writer is accidentally launched; the final rename is atomic on
    the same filesystem.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    incoming = target.with_name(f".{target.name}.{os.getpid()}.incoming")
    try:
        with incoming.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(incoming, target)
    finally:
        incoming.unlink(missing_ok=True)


@torch.no_grad()
def encode_all(model, texts, tok, language, max_len, bs, dev, desc=""):
    """Encode danh sach text. ColBERT tra ve (vecs, masks); DPR tra ve (vecs, None)."""
    vecs, masks = [], []
    t0 = time.time()
    for i in range(0, len(texts), bs):
        chunk = texts[i : i + bs]
        e = tok(chunk, truncation=True, max_length=max_len, padding="max_length",
                return_tensors="pt")
        ids, m = e["input_ids"].to(dev), e["attention_mask"].to(dev)
        v = model.encode(ids, m, language)
        vecs.append(v.half().cpu())
        if model.mode == "colbert":
            masks.append(m.bool().cpu())
        if i and i % (bs * 100) == 0:
            done = i + len(chunk)
            logger.info("  %s %d/%d (%.0f/s)", desc, done, len(texts), done / (time.time() - t0))
    return torch.cat(vecs), (torch.cat(masks) if masks else None)


@torch.no_grad()
def search(model, qv, dv, dmask, dev, topk=100, dchunk=512, qchunk=16):
    """Tra ve chi so top-k cho moi query.

    ColBERT MaxSim vat chat hoa tensor (nq, nd, Lq, Ld). Voi 482 query x 2048 doc
    x 32 x 180 la 5.7 ty phan tu -> no bo nho. Phai chia nho CA HAI chieu query
    va document; chi chia document thoi la khong du.
    """
    nq = qv.size(0)
    out = torch.empty(nq, min(topk, dv.size(0)), dtype=torch.long)
    for qi in range(0, nq, qchunk):
        q = qv[qi : qi + qchunk].to(dev).float()
        parts = []
        for di in range(0, dv.size(0), dchunk):
            d = dv[di : di + dchunk].to(dev).float()
            if model.mode == "colbert":
                m = dmask[di : di + dchunk].to(dev)
                parts.append(model.score(q, d, m).cpu())
            else:
                parts.append(model.score(q, d).cpu())
        s = torch.cat(parts, dim=1)
        out[qi : qi + q.size(0)] = s.topk(min(topk, s.size(1)), dim=1).indices
    return out


def merge_topk(old_scores, old_indices, new_scores, offset, topk):
    """Merge one corpus block into exact running top-k results on CPU."""
    nq, width = new_scores.shape
    new_indices = torch.arange(
        offset, offset + width, dtype=torch.long
    ).expand(nq, -1)
    scores = torch.cat((old_scores, new_scores), dim=1)
    indices = torch.cat((old_indices, new_indices), dim=1)
    # Stable order makes exact ties deterministic: earlier corpus indices win.
    # Old candidates precede new candidates and are themselves already in
    # corpus-index tie order, so block boundaries cannot change the ranking.
    positions = torch.argsort(
        scores, dim=1, descending=True, stable=True
    )[:, :min(topk, scores.size(1))]
    return scores.gather(1, positions), indices.gather(1, positions)


@torch.no_grad()
def stream_search_corpus(
    model, qv, corpus_path, tok, language, max_len, bs, dev,
    topk=100, block_size=512, qchunk=16,
):
    """Encode and search corpus blocks without retaining all token vectors.

    For Chinese MIRACL-like corpora the legacy evaluator materialized roughly
    227 GiB of ColBERT token embeddings per run. This computes the identical
    exhaustive scores but retains only one document block plus exact running
    top-k scores/indices. Document ids are lightweight and preserve the input
    order needed to map final global indices.
    """
    docids = []
    best_scores = torch.full((qv.size(0), topk), -torch.inf, dtype=torch.float32)
    best_indices = torch.full((qv.size(0), topk), -1, dtype=torch.long)
    block_ids, block_texts = [], []
    done = 0
    t0 = time.time()

    def consume(ids, texts, offset):
        nonlocal best_scores, best_indices
        dv, dm = encode_all(
            model, texts, tok, language, max_len, bs, dev, desc="doc-block"
        )
        d = dv.to(dev).float()
        dmask = dm.to(dev) if dm is not None else None
        for qi in range(0, qv.size(0), qchunk):
            q = qv[qi:qi + qchunk].to(dev).float()
            if model.mode == "colbert":
                scores = model.score(q, d, dmask).cpu()
            else:
                scores = model.score(q, d).cpu()
            values, indices = merge_topk(
                best_scores[qi:qi + q.size(0)],
                best_indices[qi:qi + q.size(0)],
                scores, offset, topk,
            )
            best_scores[qi:qi + q.size(0)] = values
            best_indices[qi:qi + q.size(0)] = indices
        del dv, dm, d, dmask

    with Path(corpus_path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            body = (row.get("text") or "").strip()
            block_ids.append(row["docid"])
            block_texts.append(f"{title} {body}".strip() if title else body)
            if len(block_ids) == block_size:
                consume(block_ids, block_texts, done)
                docids.extend(block_ids)
                done += len(block_ids)
                block_ids, block_texts = [], []
                if done % (block_size * 100) == 0:
                    logger.info("  stream doc %d (%.0f/s)", done, done / (time.time() - t0))
        if block_ids:
            consume(block_ids, block_texts, done)
            docids.extend(block_ids)
            done += len(block_ids)
    logger.info("  stream doc complete: %d (%.0f/s)", done, done / (time.time() - t0))
    if (best_indices < 0).any():
        raise RuntimeError("streaming corpus has fewer documents than requested top-k")
    return docids, best_indices



def _run_xlmr(a, model, tok, dev, ckpt):
    """Duong eval cho nhanh XLM-R + adapter tu gan.

    Khac nhanh X-MOD: khong co bundle embeddings (XLM-R khong co co che do), nen
    ca hai phia dung chung embeddings goc — khong can doi qua lai.
    """
    root = Path(a.data) / a.lang
    topics = load_topics(a.queries_file or (root / "topics.tsv"))
    qrels = load_qrels(root / "qrels.tsv")
    topics = {q: t for q, t in topics.items() if q in qrels}
    logger.info("%s: %d queries | q=%s doc=%s stream=%s",
                a.lang, len(topics), a.query_lang, a.doc_lang, a.stream_corpus)

    qids = list(topics)
    qv, _ = encode_all(model, [topics[q] for q in qids], tok, a.query_lang, a.q_len, a.bs, dev, "q")
    if a.stream_corpus:
        docids, idx = stream_search_corpus(
            model, qv, root / "corpus.jsonl", tok, a.doc_lang, a.d_len,
            a.bs, dev, topk=100, block_size=a.corpus_block,
        )
    else:
        docids, texts = load_corpus(root / "corpus.jsonl")
        logger.info("materialize %d passages", len(docids))
        dv, dm = encode_all(model, texts, tok, a.doc_lang, a.d_len, a.bs, dev, "doc")
        idx = search(model, qv, dv, dm, dev, topk=100)
    run = {q: [docids[j] for j in idx[i].tolist()] for i, q in enumerate(qids)}
    m = evaluate(run, qrels)

    if a.dump_run:
        write_json_atomic(a.dump_run, run)

    rec = {"tag": a.tag or "xlmr", "head": ckpt["mode"], "setting": a.setting,
           "lang": a.lang, "backbone": "xlmr", "doc_lang": a.doc_lang,
           "query_lang": a.query_lang, "bundle": a.bundle, "retriever": a.retriever,
           "checkpoint_step": ckpt.get("step"), "model": a.model,
           "tokenizer": a.tokenizer or a.model, "q_len": a.q_len, "d_len": a.d_len,
           "model_revision": a.model_revision,
           "tokenizer_revision": a.tokenizer_revision or a.model_revision,
           "data": a.data, "queries_file": a.queries_file,
           "stream_corpus": a.stream_corpus,
           "corpus_block": a.corpus_block if a.stream_corpus else None,
           **{k: v for k, v in m.items() if k != "per_query"}}
    logger.info("KET QUA %s: nDCG@10=%.4f R@100=%.4f (n=%d)",
                rec["tag"], m["nDCG@10"], m["R@100"], m["n_queries"])
    upsert_jsonl_by_tag(a.out, rec)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", required=True, help="runs/ret_*/retriever_last.pt")
    ap.add_argument("--bundle", default=None, help="language bundle cua yo (bo qua = khong nap)")
    ap.add_argument("--doc-lang", default=TARGET_LANG)
    ap.add_argument("--query-lang", default=None, help="mac dinh = doc-lang")
    ap.add_argument("--lang", default="yo", help="ngon ngu MIRACL")
    ap.add_argument("--setting", choices=["mono", "clir"], default="mono")
    ap.add_argument("--queries-file", default=None, help="ghi de topics (dung cho CLIR)")
    ap.add_argument("--data", default="data/raw/miracl")
    ap.add_argument("--model", default="facebook/xmod-base")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--q-len", type=int, default=32)
    ap.add_argument("--d-len", type=int, default=180)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--tag", default=None, help="ten ghi vao ket qua")
    ap.add_argument("--out", default="runs/eval_results.jsonl")
    ap.add_argument("--dump-run", default=None,
                    help="ghi ranking ra json de fuse voi BM25 (hybrid)")
    ap.add_argument("--stream-corpus", action="store_true",
                    help="exact exhaustive top-k with bounded embedding RAM (XLM-R)")
    ap.add_argument("--corpus-block", type=int, default=512)
    a = ap.parse_args()
    a.query_lang = a.query_lang or a.doc_lang
    # `setting` is metadata/protocol labeling, while the actual language modules
    # are selected by query_lang/doc_lang.  Do not silently record an
    # English-query/Yoruba-document run as monolingual if a launcher omitted the
    # otherwise redundant flag.
    if (
        a.query_lang == SOURCE_LANG and a.doc_lang == TARGET_LANG
    ) or Path(a.data).name.startswith("ciral"):
        a.setting = "clir"

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(a.retriever, map_location="cpu", weights_only=False)
    bb = ckpt.get("backbone", "xmod")
    logger.info("retriever mode=%s step=%s backbone=%s", ckpt["mode"], ckpt.get("step"), bb)

    if bb == "xlmr":
        if ckpt.get("adapter_architecture") != "per_language_pre_ln_v2":
            raise SystemExit(
                "XLM-R checkpoint dung adapter v1 co shared pre_ln. Artifact nay "
                "chi la diagnostic va bi chan khoi paper eval; can retrain v2."
            )
        # Artifact breadth tu khai bao ten target. Artifact Yoruba legacy
        # khong co hai field nay va van map ve en_XX/yo_NG.
        from xir.modeling import xlmr_adapter as XA
        bundle_state = None
        source_language = SOURCE_LANG
        target_language = TARGET_LANG
        if a.bundle:
            bundle_state = torch.load(a.bundle, map_location="cpu", weights_only=False)
            source_language = bundle_state.get("source_language", SOURCE_LANG)
            target_language = bundle_state.get("target_language", TARGET_LANG)
        requested_languages = {
            source_language, target_language, a.query_lang, a.doc_lang,
        }
        model = XlmrRetriever(
            a.model, mode=ckpt["mode"], dim=ckpt["dim"], dtype=torch.float32,
            revision=a.model_revision,
        )
        for language in sorted(requested_languages):
            model.add_language(language)
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        # Retriever checkpoint chi co English adapter; target adapter vua tao
        # de nap artifact language rieng. Moi mismatch khac la artifact/code sai.
        allowed_new = requested_languages - {SOURCE_LANG}
        bad_missing = [
            k for k in missing
            if not any(f".adapters.{language}." in k for language in allowed_new)
        ]
        if bad_missing or unexpected:
            raise SystemExit(
                f"XLM-R retriever mismatch: missing={bad_missing[:20]} "
                f"unexpected={unexpected[:20]}"
            )
        if a.bundle:
            st = bundle_state
            if st.get("adapter_architecture") != "per_language_pre_ln_v2":
                raise SystemExit("target adapter XLM-R khong phai kien truc v2")
            if st.get("model") != a.model:
                raise SystemExit(
                    f"target adapter model={st.get('model')!r} "
                    f"nhung eval model={a.model!r}"
                )
            if st.get("model_revision") != a.model_revision:
                raise SystemExit(
                    f"target adapter revision={st.get('model_revision')!r} "
                    f"nhung eval revision={a.model_revision!r}"
                )
            if st.get("retriever_step") is not None and (
                st["retriever_step"] != ckpt.get("step")
            ):
                raise SystemExit(
                    f"target adapter anchor step={st['retriever_step']} "
                    f"nhung retriever step={ckpt.get('step')}"
                )
            if a.query_lang not in {source_language, target_language} or (
                a.doc_lang not in {source_language, target_language}
            ):
                raise SystemExit(
                    "XLM-R bundle chi hop le cho source/target da khai bao: "
                    f"{source_language}/{target_language}; nhan "
                    f"query={a.query_lang} doc={a.doc_lang}"
                )
            XA.load_adapter_state(model.backbone, target_language, st["adapter"])
            logger.info("nap adapter %s vao module %s", a.bundle, target_language)
        model = model.to(dev).eval()
        tok = AutoTokenizer.from_pretrained(
            a.tokenizer or a.model,
            revision=a.tokenizer_revision or a.model_revision,
        )
        return _run_xlmr(a, model, tok, dev, ckpt)

    model = XmodRetriever(
        a.model, mode=ckpt["mode"], dim=ckpt["dim"], dtype=torch.float32,
        revision=a.model_revision,
    )

    # Neu checkpoint da co module yo (vi retriever duoc tao sau khi them), tao truoc khi load.
    if TARGET_LANG in ckpt.get("languages", []) and TARGET_LANG not in model.config.languages:
        X.add_language_module(model.backbone, TARGET_LANG, donor=None)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"X-MOD retriever mismatch: missing={missing[:20]} "
            f"unexpected={unexpected[:20]}"
        )
    model = model.to(dev).eval()

    # Embeddings cua X-MOD DUNG CHUNG cho moi ngon ngu, con bundle thi mang theo
    # embeddings rieng cua Yoruba. Nen khi hai phia dung hai module khac nhau
    # (CLIR: query en_XX, doc yo_NG) ta KHONG the encode ca hai trong cung mot
    # trang thai model — neu nap bundle roi encode het thi query tieng Anh cung
    # bi chay qua embeddings da chinh cho Yoruba.
    # Giai phap: giu ca hai ban embeddings, doi qua lai giua hai lan encode.
    emb_base = X.snapshot_embeddings(model.backbone)
    emb_bundle = None
    if a.bundle:
        bundle_meta = torch.load(a.bundle, map_location="cpu", weights_only=False)
        if (
            bundle_meta.get("model_revision") is not None
            and a.model_revision is not None
            and bundle_meta["model_revision"] != a.model_revision
        ):
            raise SystemExit(
                f"bundle model revision={bundle_meta['model_revision']} "
                f"nhung eval revision={a.model_revision}"
            )
        if TARGET_LANG not in model.config.languages:
            X.add_language_module(model.backbone, TARGET_LANG, donor=None)
            model = model.to(dev)
        X.load_language_bundle(model.backbone, a.bundle)
        emb_bundle = X.snapshot_embeddings(model.backbone)
        logger.info("da nap bundle %s", a.bundle)

    for lg in (a.doc_lang, a.query_lang):
        if lg not in model.config.languages:
            raise SystemExit(f"model khong co module {lg!r}; can --bundle?")

    # xmod-large-prenorm khong phat hanh tokenizer rieng; checkpoint retriever
    # large duoc train bang tokenizer xmod-base. Truoc day nhanh X-MOD bo qua
    # --tokenizer o day, nen eval large se fail sau nhieu gio train.
    tok = AutoTokenizer.from_pretrained(
        a.tokenizer or a.model,
        revision=a.tokenizer_revision or a.model_revision,
    )
    root = Path(a.data) / a.lang
    topics = load_topics(a.queries_file or (root / "topics.tsv"))
    qrels = load_qrels(root / "qrels.tsv")
    docids, texts = load_corpus(root / "corpus.jsonl")
    topics = {q: t for q, t in topics.items() if q in qrels}
    logger.info("%s: %d queries, %d passages", a.lang, len(topics), len(docids))
    logger.info("doc-lang=%s query-lang=%s setting=%s", a.doc_lang, a.query_lang, a.setting)

    qids = list(topics)

    def emb_for(lang: str):
        """Ban embeddings dung cho mot ngon ngu.

        yo_NG di kem embeddings trong bundle; moi ngon ngu trong 81 ngon ngu goc
        (en_XX, sw_KE, ...) phai dung embeddings GOC cua X-MOD.
        """
        if lang == TARGET_LANG and emb_bundle is not None:
            return emb_bundle
        return emb_base

    if emb_bundle is not None and a.query_lang != a.doc_lang:
        logger.info("query va doc dung hai bo embeddings khac nhau -> encode rieng luot")

    X.restore_embeddings(model.backbone, emb_for(a.query_lang))
    qv, _ = encode_all(model, [topics[q] for q in qids], tok, a.query_lang, a.q_len, a.bs, dev, "q")
    X.restore_embeddings(model.backbone, emb_for(a.doc_lang))
    dv, dm = encode_all(model, texts, tok, a.doc_lang, a.d_len, a.bs, dev, "doc")

    idx = search(model, qv, dv, dm, dev, topk=100)
    run = {q: [docids[j] for j in idx[i].tolist()] for i, q in enumerate(qids)}
    m = evaluate(run, qrels)

    if a.dump_run:
        write_json_atomic(a.dump_run, run)
        logger.info("ghi ranking -> %s (de fuse voi BM25)", a.dump_run)

    rec = {
        "tag": a.tag or f"{ckpt['mode']}_{a.setting}_doc-{a.doc_lang}_q-{a.query_lang}"
        + (f"_{Path(a.bundle).parent.name}" if a.bundle else "_nobundle"),
        "head": ckpt["mode"], "setting": a.setting, "lang": a.lang,
        "doc_lang": a.doc_lang, "query_lang": a.query_lang,
        "bundle": a.bundle, "retriever": a.retriever,
        "checkpoint_step": ckpt.get("step"), "backbone": bb,
        "model": a.model, "tokenizer": a.tokenizer or a.model,
        "model_revision": a.model_revision,
        "tokenizer_revision": a.tokenizer_revision or a.model_revision,
        "q_len": a.q_len, "d_len": a.d_len,
        "data": a.data, "queries_file": a.queries_file, **m,
    }
    logger.info("KET QUA %s: nDCG@10=%.4f R@100=%.4f (n=%d)",
                rec["tag"], m["nDCG@10"], m["R@100"], m["n_queries"])
    upsert_jsonl_by_tag(a.out, rec)


if __name__ == "__main__":
    main()
