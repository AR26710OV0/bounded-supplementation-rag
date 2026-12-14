# -*- coding: utf-8 -*-
"""X3 summary: per-question CSV, layered-results CSV and paired-test JSON.

The definitions below are the ones frozen for the manuscript:
- main metric: overall EAcc over the 272 questions; layers follow gold.answerability
  (initial/supplement/insufficient).
- three paired comparisons: M1+_bm25 vs M1+_fused, M4_bm25 vs M4_fused (primary), M4_fused vs M1+_fused (reference).
- exact binomial McNemar on discordant pairs plus 10,000 paired bootstraps for the 95% CI of the difference;
  Holm correction across the three comparisons.
"""
import csv
import io
import json
import math
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results", "x3")
RAW = os.path.join(RES, "raw_per_question.jsonl")
REL_RAW = os.path.relpath(RAW, ROOT).replace(os.sep, "/")
SEED = 20261208
BOOT = 10000
ARMS = ["M1+_fused", "M1+_bm25", "M4_fused", "M4_bm25"]
LAYERS = ["initial", "supplement", "insufficient"]
LNAME = {"initial": "初始可回答", "supplement": "补证后可回答", "insufficient": "证据不足"}


def read_jsonl(p):
    return [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail), b, c


def boot_diff(pairs, n=BOOT, seed=SEED):
    """pairs: [(a_correct, b_correct)]; return the mean of b-a with its 95% CI."""
    rnd = random.Random(seed)
    diffs = []
    m = len(pairs)
    for _ in range(n):
        s = 0.0
        for _ in range(m):
            a, b = pairs[rnd.randrange(m)]
            s += (b - a)
        diffs.append(s / m)
    diffs.sort()
    lo = diffs[int(0.025 * n)]
    hi = diffs[int(0.975 * n) - 1]
    return sum(diffs) / n, [lo, hi]


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        v = min(1.0, max(prev, (m - i) * p))
        out[k] = round(v, 6)
        prev = v
    return out


def main():
    rows = read_jsonl(RAW)
    byq = defaultdict(dict)
    meta = {}
    for r in rows:
        byq[r["question_id"]][r["arm"]] = r
        meta[r["question_id"]] = r
    qids = sorted(byq)
    complete = [q for q in qids if all(a in byq[q] for a in ARMS)]
    print("records %d / questions %d / all four arms %d" % (len(rows), len(qids), len(complete)))

    # ---- per-question CSV ----
    path_pq = os.path.join(RES, "per_question.csv")
    cols = ["question_id", "company_id", "answerability", "task_type", "question"]
    for a in ARMS:
        cols += ["%s_eacc" % a, "%s_calls" % a, "%s_ctx_n" % a,
                 "%s_gold_hit" % a, "%s_insufficient" % a, "%s_judge_reason" % a,
                 "%s_answer" % a]
    with io.open(path_pq, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for q in complete:
            row = [q, meta[q]["company_id"], meta[q]["answerability"],
                   meta[q].get("task_type", ""), meta[q]["question"]]
            for a in ARMS:
                r = byq[q][a]
                row += [r["eacc"], r["calls"], r["ctx_n"], "%d/%d" % (r["gold_hit"], r["gold_n"]),
                        int(bool(r["insufficient"])), r["judge_reason"], (r["answer"] or "")[:400]]
            w.writerow(row)
    print("wrote", path_pq)

    # ---- layered results ----
    def agg(seg, arm):
        s = [byq[q][arm] for q in seg]
        n = len(s)
        if not n:
            return None
        return {"n": n,
                "eacc": round(sum(x["eacc"] for x in s) / n, 4),
                "refusal_rate": round(sum(1 for x in s if x["insufficient"]) / n, 4),
                "mean_calls": round(sum(x["calls"] for x in s) / n, 2),
                "mean_ctx_n": round(sum(x["ctx_n"] for x in s) / n, 2),
                "gold_recall": round(sum(x["gold_hit"] for x in s) / max(1, sum(x["gold_n"] for x in s)), 4),
                "mean_latency_s": round(sum(x["latency_s"] for x in s) / n, 1)}

    path_layer = os.path.join(RES, "by_layer.csv")
    with io.open(path_layer, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "layer_cn", "arm", "n", "eacc", "refusal_rate", "mean_calls",
                    "mean_ctx_n", "gold_recall", "mean_latency_s"])
        for layer in ["ALL"] + LAYERS:
            seg = complete if layer == "ALL" else [q for q in complete if meta[q]["answerability"] == layer]
            for a in ARMS:
                s = agg(seg, a)
                if s:
                    w.writerow([layer, "overall" if layer == "ALL" else LNAME[layer], a, s["n"],
                                s["eacc"], s["refusal_rate"], s["mean_calls"], s["mean_ctx_n"],
                                s["gold_recall"], s["mean_latency_s"]])
    print("wrote", path_layer)

    # ---- paired tests ----
    def compare(seg, a, b):
        pairs = [(byq[q][a]["eacc"], byq[q][b]["eacc"]) for q in seg]
        b01 = sum(1 for x, y in pairs if x == 0 and y == 1)   # a wrong, b right
        c10 = sum(1 for x, y in pairs if x == 1 and y == 0)   # a right, b wrong
        p, b_, c_ = mcnemar(b01, c10)
        mean, ci = boot_diff(pairs)
        ea = sum(x for x, _ in pairs) / len(pairs)
        eb = sum(y for _, y in pairs) / len(pairs)
        return {"n": len(pairs), "eacc_A": round(ea, 4), "eacc_B": round(eb, 4),
                "diff_B_minus_A_pp": round((eb - ea) * 100, 2),
                "mcnemar": {"b_only_B_correct": b_, "c_only_A_correct": c_, "p": round(p, 6)},
                "bootstrap_diff_B_minus_A": {"mean": round(mean, 4),
                                             "ci95": [round(ci[0], 4), round(ci[1], 4)]}}

    main_cmp = {}
    for name, a, b in [("M1+_bm25_minus_M1+_fused", "M1+_fused", "M1+_bm25"),
                       ("M4_bm25_minus_M4_fused", "M4_fused", "M4_bm25"),
                       ("M4_fused_minus_M1+_fused", "M1+_fused", "M4_fused")]:
        main_cmp[name] = compare(complete, a, b)
    hp = holm({k: v["mcnemar"]["p"] for k, v in main_cmp.items()})
    for k, v in main_cmp.items():
        v["holm_p"] = hp[k]

    layer_cmp = {}
    for layer in LAYERS:
        seg = [q for q in complete if meta[q]["answerability"] == layer]
        layer_cmp[LNAME[layer]] = {
            n: compare(seg, a, b) for n, a, b in
            [("M1+_bm25_minus_M1+_fused", "M1+_fused", "M1+_bm25"),
             ("M4_bm25_minus_M4_fused", "M4_fused", "M4_bm25")]}

    # direction: which arm errs more often (coarse split by failure type)
    def fail_profile(arm):
        s = [byq[q][arm] for q in complete]
        return {"eacc": round(sum(x["eacc"] for x in s) / len(s), 4),
                "refusal": sum(1 for x in s if x["insufficient"]),
                "rejected_all": sum(1 for x in s if (x["n_findings"] == 0 and x["n_rejected"] > 0)),
                "answered_wrong": sum(1 for x in s if not x["eacc"] and not x["insufficient"]),
                "empty_ctx": sum(1 for x in s if x["ctx_n"] == 0),
                "gold_miss": sum(1 for x in s if x["gold_hit"] == 0 and x["gold_n"] > 0)}

    out = {"meta": {"raw": REL_RAW, "n_rows": len(rows), "n_questions": len(complete),
                    "seed": SEED, "bootstrap_n": BOOT,
                    "note": "main metric: overall EAcc over the 272 questions; layers follow D04 answerability; "
                            "both M4 arms use the m4fix thousands-separator repair (see preregistration amendment 1)"},
           "overall": {a: agg(complete, a) for a in ARMS},
           "main_comparisons": main_cmp,
           "layer_comparisons": layer_cmp,
           "fail_profile": {a: fail_profile(a) for a in ARMS}}
    path_cmp = os.path.join(RES, "paired_tests.json")
    json.dump(out, io.open(path_cmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path_cmp)
    print(json.dumps(out["overall"], ensure_ascii=False, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "bootstrap_diff_B_minus_A"}
                      for k, v in main_cmp.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
