"""E1: retrieval comparison (R1 BM25 / R2 vector only / R3 keyword rules / R4 fusion).

The full passage library (D0 union D+) is indexed. Answerable questions are
scored with Recall@5/10, nDCG@5 and full-group hit@5; insufficient-evidence
questions are reported through a top-1 similarity proxy because recall is not
defined for them.

Outputs (results/E1/): summary.jsonl, per_question.jsonl, leak_cases.jsonl, extra.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

import common  # noqa: E402
import exp_common  # noqa: E402
import metrics  # noqa: E402

TOPK = 10
METHODS = ["R1", "R2", "R3", "R4"]
NAMES = {"R1": "R1 BM25", "R2": "R2 vector only",
         "R3": "R3 keyword rules", "R4": "R4 fusion (this paper)"}


def main():
    ap = argparse.ArgumentParser(description="E1 retrieval comparison")
    ap.add_argument("--topk", type=int, default=TOPK)
    args = ap.parse_args()

    data = exp_common.load_all()
    test_qs = [q for q in data["d03"] if q["split"] == "test"]
    companies = sorted({q["company_id"] for q in test_qs})
    common.log("E1: %d test questions across %d companies" % (len(test_qs), len(companies)))

    rets = {}
    for cid in companies:
        rets[cid] = exp_common.build_retrievers(
            cid, data["d02"], data["pools"], data["meta_by_doc"], index="full")
        common.log("[%s] full-library passages: %d" % (cid, len(rets[cid]["passages"])))

    agg = {m: {"r5": [], "r10": [], "ndcg5": [], "grp": []} for m in METHODS}
    per_q = []
    for q in test_qs:
        cid = q["company_id"]
        gold = data["gold_by_q"][q["question_id"]]
        gs = gold["gold_sets"]
        r = rets[cid]
        ranks = {
            "R1": r["bm"].rank(q["question"], args.topk),
            "R2": r["vec"].rank(q["question"], args.topk),
            "R3": r["kw"].rank(q["question"], args.topk),
            "R4": r["fused"].rank(q["question"], args.topk),
        }
        row = {"question_id": q["question_id"], "company_id": cid,
               "answerability": q["answerability"]}
        for m in METHODS:
            ids = [pid for pid, *_ in ranks[m]]
            row[m] = ids
            if q["answerability"] == "insufficient":
                continue
            agg[m]["r5"].append(metrics.recall_at_k(ids, gs, 5))
            agg[m]["r10"].append(metrics.recall_at_k(ids, gs, 10))
            agg[m]["ndcg5"].append(metrics.ndcg_at_k(ids, gs, 5))
            agg[m]["grp"].append(metrics.group_hit(ids, gs, 5))
        per_q.append(row)

    # Insufficient-evidence proxy: share of questions whose top-1 vector
    # similarity is below 0.30 (no relevant result).
    ins_qs = [q for q in test_qs if q["answerability"] == "insufficient"]
    ins_top1 = []
    for q in ins_qs:
        vr = rets[q["company_id"]]["vec"].rank(q["question"], 1)
        ins_top1.append(vr[0][1] if vr else 0.0)
    ins_ratio = (sum(1 for s in ins_top1 if s < 0.30) / len(ins_top1)) if ins_top1 else None

    summary_rows = []
    for m in METHODS:
        summary_rows.append({
            "method": NAMES[m],
            "Recall@5": round(metrics.macro(agg[m]["r5"]), 4),
            "Recall@10": round(metrics.macro(agg[m]["r10"]), 4),
            "nDCG@5": round(metrics.macro(agg[m]["ndcg5"]), 4),
            "group_hit@5": round(metrics.macro(agg[m]["grp"]), 4),
            "n_answerable": len(agg[m]["r5"]),
        })

    common.write_jsonl(exp_common.result_path("E1", "summary.jsonl"), summary_rows)
    common.write_jsonl(exp_common.result_path("E1", "per_question.jsonl"), per_q)

    leaks = []
    for row, q in zip(per_q, test_qs):
        if q["answerability"] == "insufficient":
            continue
        gs = data["gold_by_q"][q["question_id"]]["gold_sets"]
        gold_set = set().union(*gs["sufficient"])
        miss = [p for p in gold_set if p not in row["R4"][:10]]
        if miss:
            leaks.append({"question_id": row["question_id"], "missed_pids": miss,
                          "r4_top5": row["R4"][:5]})
    common.write_jsonl(exp_common.result_path("E1", "leak_cases.jsonl"), leaks)

    extra = {
        "insufficient_n": len(ins_qs),
        "insufficient_top1_lt_030": ins_ratio,
        "insufficient_top1_mean": round(sum(ins_top1) / len(ins_top1), 4) if ins_top1 else None,
    }
    with open(exp_common.result_path("E1", "extra.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)
    common.log("E1 summary: " + json.dumps(summary_rows, ensure_ascii=False))
    common.log("E1 insufficient proxy: " + json.dumps(extra, ensure_ascii=False))


if __name__ == "__main__":
    main()
