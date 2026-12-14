# -*- coding: utf-8 -*-
"""Shared experiment framework: data loading, per-company retriever construction (D0 initial pool, D+ supplement
pool), run manifests and resume."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import retrieval


def load_all():
    d01 = common.read_jsonl(os.path.join(common.DATA, "D01_source_manifest.jsonl"))
    d02 = common.read_jsonl(os.path.join(common.DATA, "D02_passages.jsonl"))
    d03 = common.read_jsonl(os.path.join(common.DATA, "D03_questions.jsonl"))
    d04 = common.read_jsonl(os.path.join(common.DATA, "D04_gold_evidence.jsonl"))
    d05 = common.read_jsonl(os.path.join(common.DATA, "D05_graph_snapshot.jsonl"))
    d06 = common.read_jsonl(os.path.join(common.DATA, "D06_supplement_manifest.jsonl"))
    meta_by_doc = {d["doc_id"]: {"title": d["title"], "source_type": d["source_type"],
                                 "pub_date": d["pub_date"]} for d in d01}
    by_id = {p["passage_id"]: p for p in d02}
    gold_by_q = {g["question_id"]: g for g in d04}
    pools = {r["company_id"]: r for r in d06}
    return {"d01": d01, "d02": d02, "d03": d03, "d04": d04, "d05": d05, "d06": d06,
            "meta_by_doc": meta_by_doc, "by_id": by_id, "gold_by_q": gold_by_q, "pools": pools}


def company_passages(d02, cid):
    return [p for p in d02 if p["company_id"] == cid]


def build_retrievers(cid, d02, pools, meta_by_doc, index="initial", diversity=True):
    """Build the retriever bundle of one company.

    index: initial -> D0 pool (pipeline initial retrieval); supplement -> D+ pool (supplement search);
           full -> the whole corpus (E1 retrieval comparison).
    diversity: False -> diversity-removal ablation (the per-document passage cap is disabled).
    """
    pool = pools.get(cid) or {}
    if index == "initial":
        docset = set(pool.get("D0_docs") or [])
    elif index == "supplement":
        docset = set(pool.get("Dplus_docs") or [])
    else:
        docset = None
    passages = [p for p in d02 if p["company_id"] == cid]
    if docset is not None:
        passages = [p for p in passages if p["doc_id"] in docset]
    meta = {d: meta_by_doc[d] for d in {p["doc_id"] for p in passages} if d in meta_by_doc}
    bm = retrieval.BM25Retriever(passages)
    kw = retrieval.KeywordRuleRetriever(passages, meta)
    vec = retrieval.VectorRetriever(passages, company_id=cid)
    fused = retrieval.FusedRetriever(kw, bm, vec, passages, meta,
                                     doc_cap=3 if diversity else 999)
    return {"bm": bm, "kw": kw, "vec": vec, "fused": fused, "passages": passages}


def freeze_manifest(tag, methods, notes=""):
    """D07: freeze the run configuration (called once before the formal experiments)."""
    rows = [{
        "manifest_tag": tag, "frozen_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "gen_model": "glm-4-flash", "judge_model": "glm-4.5-flash",
        "embed_model": "Qwen/Qwen3-Embedding-0.6B", "tokenizer": "jieba",
        "configs": {k: {"label": v["label"], "temperature": v["temperature"]}
                    for k, v in common.CONFIGS.items()},
        "methods": methods, "notes": notes,
        "data_snapshot": {
            f: common.sha256_file(os.path.join(common.DATA, f))
            for f in ["D01_source_manifest.jsonl", "D02_passages.jsonl", "D03_questions.jsonl",
                      "D04_gold_evidence.jsonl", "D05_graph_snapshot.jsonl",
                      "D06_supplement_manifest.jsonl"]
            if os.path.exists(os.path.join(common.DATA, f))},
    }]
    common.write_jsonl(os.path.join(common.DATA, "D07_run_manifest.jsonl"), rows)
    return rows[0]


def result_path(group, name):
    d = os.path.join(common.RESULTS, group)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def load_done(path, key_fields):
    done = set()
    for r in common.read_jsonl(path):
        done.add(tuple(r.get(k) for k in key_fields))
    return done
