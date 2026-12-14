# -*- coding: utf-8 -*-
"""X11 model swap: M1+ / M2 / M4 over the 272 questions, same code and prompts, only the generator changes.

Three differences from X3:
  1. arms become M1+ (single pass over the full pool), M2 (initial pool plus one fixed follow-up round),
   M4 (gap-driven supplementation up to 2 rounds, verification, graph);
  2. the generator is given on the command line (the judge is fixed, see --judge);
  3. records also store cited_pids so citation support can be computed.

Speed-up: generate all three arms of a question first, then call the judge back to back; memory holds one 8B model,
so each question swaps models twice instead of twice per record.

Resume: deduplicate by (question_id, arm).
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
RESULTS = os.path.join(ROOT, "results", "x11")
os.makedirs(RESULTS, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e2_e4_generation"))

import common, exp_common, pipeline  # noqa: E402
import run_generation as run_m1m4  # noqa: E402

D05 = os.path.join(DATA, "D05_graph_snapshot.jsonl")

ARMS = [
    ("M1+", "M1", "full"),
    ("M2", "M2", "initial"),
    ("M4", "M4", "initial"),
]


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--judge", default="qwen3:8b")
    ap.add_argument("--arms", nargs="*", default=[a[0] for a in ARMS])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run_m1m4.JUDGE = args.judge
    run_m1m4.install_backend(args.model)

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
    common.log("X11: %d questions x %d arms; model %s; judge %s; %d records already done"
               % (len(qs), len(arms), args.model, args.judge, len(done)))

    cache = {}
    t_start = time.time()
    n_this = 0
    for i, q in enumerate(qs, 1):
        todo = [a for a in arms if (q["question_id"], a[0]) not in done]
        if not todo:
            continue
        cid = q["company_id"]
        gold = gold_by_q.get(q["question_id"], {})
        gpids = gold_pids(gold)
        pending = []

        # ---- generation: the three arms run in a row, the model is loaded once ----
        for arm, method, index in todo:
            key = (cid, index)
            if key not in cache:
                common.log("  building retriever %s %s" % (cid, index))
                cache[key] = exp_common.build_retrievers(cid, D["d02"], D["pools"],
                                                         D["meta_by_doc"], index=index)
            ret = cache[key]
            supp = None
            if method in ("M2", "M4"):
                skey = (cid, "supplement")
                if skey not in cache:
                    common.log("  building supplement pool %s" % cid)
                    cache[skey] = exp_common.build_retrievers(cid, D["d02"], D["pools"],
                                                              D["meta_by_doc"], index="supplement")
                supp = cache[skey]["fused"]
            t0 = time.time()
            try:
                row = pipeline.run_question(
                    q["question"], ret, by_id, supplement_pool=supp, method=method,
                    temperature=0.1, graph_edges=graph_by_cid.get(cid, []),
                    relation_hint=bool(gold.get("relation_tail")), retriever="fused")
            except Exception as e:
                row = {"question": q["question"], "method": method, "answer": "", "findings": [],
                       "rejected": [], "insufficient": True, "idx2pid": {},
                       "trace": {"error": "%s: %s" % (type(e).__name__, str(e)[:150])}}
            pending.append((arm, method, index, row, round(time.time() - t0, 1)))

        # ---- judging: call the judge back to back for one question to avoid swapping models ----
        for arm, method, index, row, dt in pending:
            eacc, why = run_m1m4.judge(gold, q["question"], row)
            idx2pid = row.get("idx2pid") or {}
            i2p = {}
            for k, v in idx2pid.items():
                try:
                    i2p[int(k)] = v
                except (TypeError, ValueError):
                    continue
            ctx_pids = set(i2p.values())
            cited = set()
            find_cites = []
            for fd in row.get("findings") or []:
                ids = []
                for e in fd.get("evidence") or []:
                    try:
                        pid = i2p.get(int(e))
                    except (TypeError, ValueError):
                        pid = None
                    if pid:
                        ids.append(pid)
                cited |= set(ids)
                find_cites.append({"text": str(fd.get("text", ""))[:200], "pids": ids})
            hit = [p for p in gpids if p in ctx_pids]
            rec = {
                "question_id": q["question_id"], "company_id": cid, "arm": arm,
                "method": method, "retriever": "fused", "index": index,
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
                "ctx_n": len(ctx_pids), "cited_pids": sorted(cited),
                "findings_cites": find_cites,
                "graph_injected": (row.get("trace") or {}).get("graph_injected", []),
                "gold_n": len(gpids), "gold_hit": len(hit),
                "eacc": eacc, "judge_reason": why,
                "latency_s": dt, "model": args.model,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done.add((q["question_id"], arm))
            n_this += 1
            if n_this % 20 == 0:
                el = time.time() - t_start
                common.log("[%d/%d] %s %s EAcc=%d (%.1fs) %d records done, %.0f min elapsed"
                           % (i, len(qs), q["question_id"], arm, eacc, dt, n_this, el / 60))
    f.close()
    meta = {"model": args.model, "judge": args.judge, "arms": [a[0] for a in arms],
            "n_questions": len(qs), "out": args.out, "graph_snapshot": D05,
            "n_graph_edges": len(D["d05"]), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_min": round((time.time() - t_start) / 60, 1)}
    json.dump(meta, io.open(os.path.join(RESULTS, "x11_run_meta_%s.json"
                                        % args.model.replace(":", "-")), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    common.log("done: %s (%d new records)" % (args.out, n_this))


if __name__ == "__main__":
    main()
