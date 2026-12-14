# -*- coding: utf-8 -*-
"""X3 end-to-end four-arm runner: M1+ / M4 x fused / BM25-only over the same 272 test questions.

Arms (2x2, only the retriever changes):
  M1+_fused : single pass over the full pool (initial + supplement) with three-channel weighted RRF
  M1+_bm25  : single pass over the full pool with BM25 only
  M4_fused  : start from the initial pool, gap-driven supplementation up to 2 rounds (supplement pool), citation
            verification, verbatim check, graph injection, fused retrieval
  M4_bm25   : as above, with retrieval and supplementation on BM25 only

Generation and judging use a local Ollama qwen3:8b; the frozen definitions are the ones used in the manuscript.
Resume: deduplicate by (question_id, arm); records already on disk are not re-run.
"""
import argparse
import io
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results", "x3")
os.makedirs(RESULTS, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e2_e4_generation"))

import common, exp_common, pipeline, retrieval  # noqa: E402
import run_generation as run_m1m4  # noqa: E402

D05 = os.path.join(DATA, "D05_graph_snapshot.jsonl")
MODEL = "qwen3:8b"
JUDGE = "qwen3:8b"

# (arm, method, index mode, retriever key)
ARMS = [
    ("M1+_fused", "M1", "full", "fused"),
    ("M1+_bm25", "M1", "full", "bm25"),
    ("M4_fused", "M4", "initial", "fused"),
    ("M4_bm25", "M4", "initial", "bm25"),
]


class BM25Only:
    """BM25-only adapter: extend (pid, score) to (pid, score, rank) and apply the same per-document
    passage cap as the fused arm (doc_cap=3), so the two arms differ only in the ranker."""

    def __init__(self, bm, by_id, doc_cap=3):
        self.bm, self.by_id, self.doc_cap = bm, by_id, doc_cap

    def rank(self, query, topk=50):
        cand = self.bm.rank(query, topk=max(topk * 3, topk))
        out, seen = [], {}
        for pid, s in cand:
            try:
                doc = self.by_id[pid]["doc_id"]
            except KeyError:
                continue
            seen[doc] = seen.get(doc, 0) + 1
            if self.doc_cap and seen[doc] > self.doc_cap:
                continue
            out.append((pid, float(s), len(out) + 1))
            if len(out) >= topk:
                break
        return out


def build(cid, D, index, kind):
    """kind=fused goes through exp_common; kind=bm25 builds BM25 only (skips the vector model to save time)."""
    pool = D["pools"].get(cid) or {}
    if kind == "fused":
        return exp_common.build_retrievers(cid, D["d02"], D["pools"], D["meta_by_doc"],
                                           index=index)
    if index == "initial":
        docset = set(pool.get("D0_docs") or [])
    elif index == "supplement":
        docset = set(pool.get("Dplus_docs") or [])
    else:
        docset = None
    passages = [p for p in D["d02"] if p["company_id"] == cid]
    if docset is not None:
        passages = [p for p in passages if p["doc_id"] in docset]
    return {"bm25": BM25Only(retrieval.BM25Retriever(passages), D["by_id"]),
            "passages": passages}


def load_data():
    d01 = common.read_jsonl(os.path.join(common.DATA, "D01_source_manifest.jsonl"))
    d02 = common.read_jsonl(os.path.join(common.DATA, "D02_passages.jsonl"))
    d03 = common.read_jsonl(os.path.join(common.DATA, "D03_questions.jsonl"))
    d04 = common.read_jsonl(os.path.join(common.DATA, "D04_gold_evidence.jsonl"))
    d06 = common.read_jsonl(os.path.join(common.DATA, "D06_supplement_manifest.jsonl"))
    d05 = common.read_jsonl(D05)
    meta_by_doc = {d["doc_id"]: {"title": d["title"], "source_type": d["source_type"],
                                 "pub_date": d["pub_date"]} for d in d01}
    by_id = {p["passage_id"]: p for p in d02}
    gold_by_q = {g["question_id"]: g for g in d04}
    pools = {r["company_id"]: r for r in d06}
    return {"d01": d01, "d02": d02, "d03": d03, "d04": d04, "d05": d05, "d06": d06,
            "meta_by_doc": meta_by_doc, "by_id": by_id, "gold_by_q": gold_by_q, "pools": pools}


def gold_pids(gold):
    out = []
    for grp in (gold.get("gold_sets") or {}).get("sufficient") or []:
        out.extend(grp)
    return out


def main():
    global MODEL, JUDGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--arms", nargs="*", default=[a[0] for a in ARMS])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(RESULTS, "x3_four_arms_raw.jsonl"))
    args = ap.parse_args()
    MODEL, JUDGE = args.model, args.judge
    run_m1m4.JUDGE = JUDGE
    run_m1m4.install_backend(MODEL)

    D = load_data()
    by_id, gold_by_q = D["by_id"], D["gold_by_q"]
    qs = [q for q in D["d03"] if q.get("split") == "test"]
    qs.sort(key=lambda q: q["question_id"])
    if args.limit:
        qs = qs[:args.limit]
    graph_by_cid = defaultdict(list)
    for e in D["d05"]:
        graph_by_cid[e["company_id"]].append(e)

    arms = [a for a in ARMS if a[0] in args.arms]
    done = set()
    if os.path.exists(args.out):
        for r in common.read_jsonl(args.out):
            done.add((r.get("question_id"), r.get("arm")))
    f = io.open(args.out, "a", encoding="utf-8")
    common.log("X3 four arms: %d questions x %d arms; %d records already done" % (len(qs), len(arms), len(done)))

    cache = {}
    t_start = time.time()
    n_done_this = 0
    for i, q in enumerate(qs, 1):
        todo = [a for a in arms if (q["question_id"], a[0]) not in done]
        if not todo:
            continue
        cid = q["company_id"]
        gold = gold_by_q.get(q["question_id"], {})
        gpids = gold_pids(gold)
        for arm, method, index, kind in todo:
            key = (cid, index, kind)
            if key not in cache:
                common.log("  building retriever %s %s %s" % (cid, index, kind))
                cache[key] = build(cid, D, index, kind)
            ret = cache[key]
            supp = None
            if method == "M4":
                skey = (cid, "supplement", kind)
                if skey not in cache:
                    common.log("  building supplement pool %s %s" % (cid, kind))
                    cache[skey] = build(cid, D, "supplement", kind)
                supp = cache[skey][kind]
            t0 = time.time()
            try:
                row = pipeline.run_question(
                    q["question"], ret, by_id, supplement_pool=supp, method=method,
                    temperature=0.1, graph_edges=graph_by_cid.get(cid, []),
                    relation_hint=bool(gold.get("relation_tail")), retriever=kind)
            except Exception as e:
                row = {"question": q["question"], "method": method, "answer": "", "findings": [],
                       "rejected": [], "insufficient": True, "idx2pid": {},
                       "trace": {"error": "%s: %s" % (type(e).__name__, str(e)[:150])}}
            eacc, why = run_m1m4.judge(gold, q["question"], row)
            ctx_pids = set((row.get("idx2pid") or {}).values())
            hit = [p for p in gpids if p in ctx_pids]
            rec = {
                "question_id": q["question_id"], "company_id": cid, "arm": arm,
                "method": method, "retriever": kind, "index": index,
                "answerability": gold.get("answerability") or q.get("answerability"),
                "task_type": q.get("task_type"), "question": q["question"],
                "answer": row.get("answer", ""), "insufficient": bool(row.get("insufficient")),
                "parse_fail": bool(row.get("parse_fail")),
                "n_findings": len(row.get("findings") or []),
                "n_rejected": len(row.get("rejected") or []),
                "reject_reasons": [r.get("reject_reason") for r in (row.get("rejected") or [])][:5],
                "calls": (row.get("trace") or {}).get("calls", 0),
                "rounds": len((row.get("trace") or {}).get("rounds") or []),
                "stop_reason": (row.get("trace") or {}).get("stop_reason", ""),
                "fallback": (row.get("trace") or {}).get("fallback", ""),
                "error": (row.get("trace") or {}).get("error", ""),
                "ctx_n": len(ctx_pids), "graph_injected": (row.get("trace") or {}).get("graph_injected", []),
                "gold_n": len(gpids), "gold_hit": len(hit),
                "eacc": eacc, "judge_reason": why,
                "latency_s": round(time.time() - t0, 1), "model": MODEL,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done.add((q["question_id"], arm))
            n_done_this += 1
            if n_done_this % 20 == 0:
                el = time.time() - t_start
                common.log("[%d/%d] %s %s EAcc=%d (%.1fs) %d records done, %.0f min elapsed"
                           % (i, len(qs), q["question_id"], arm, eacc,
                              rec["latency_s"], n_done_this, el / 60))
    f.close()
    meta = {"model": MODEL, "judge": JUDGE, "arms": [a[0] for a in arms],
            "n_questions": len(qs), "out": args.out, "graph_snapshot": D05,
            "n_graph_edges": len(D["d05"]), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_min": round((time.time() - t_start) / 60, 1)}
    json.dump(meta, io.open(os.path.join(RESULTS, "x3_run_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    common.log("done: %s (%d new records)" % (args.out, n_done_this))


if __name__ == "__main__":
    main()
