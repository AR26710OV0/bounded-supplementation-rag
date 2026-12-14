# -*- coding: utf-8 -*-
"""X2 summary: per-pair results, error rate by perturbation type, McNemar, paired bootstrap, and rule
trigger / correction / false-positive counts."""
import csv
import io
import json
import math
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results", "x2")
RAW = os.path.join(RES, "raw_per_question.jsonl")
REL_RAW = os.path.relpath(RAW, ROOT).replace(os.sep, "/")
OUT_PAIR = os.path.join(RES, "per_pair.csv")
OUT_CLASS = os.path.join(RES, "error_by_type.csv")
OUT_TEST = os.path.join(RES, "paired_tests.json")
SEED = 20261208
CLASSES = ["主体替换", "币种单位变更", "报告期间错位", "预计完成混淆", "方向反转与缺边", "待审核状态忽略"]


def read_jsonl(path):
    with io.open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def binom_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def boot_diff(y_a, y_b, n=10000, seed=SEED):
    """Paired bootstrap of error_rate(B) - error_rate(A); a negative value means fewer errors."""
    rng = random.Random(seed)
    N = len(y_a)
    ds = []
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        err_a = sum(1 - y_a[i] for i in idx) / N
        err_b = sum(1 - y_b[i] for i in idx) / N
        ds.append(err_b - err_a)
    ds.sort()
    return {"mean": round(sum(ds) / len(ds), 4),
            "ci95": [round(ds[int(0.025 * n)], 4), round(ds[int(0.975 * n) - 1], 4)]}


def acc(rows, arm):
    xs = [r["judge_correct"] for r in rows if r["arm"] == arm]
    return sum(xs) / len(xs) if xs else float("nan"), sum(xs), len(xs)


def mcnemar(rows, arm_a, arm_b):
    d = {}
    for r in rows:
        d.setdefault(r["pair_id"], {})[r["arm"]] = r["judge_correct"]
    b = c = 0
    for v in d.values():
        if arm_a in v and arm_b in v:
            if v[arm_a] == 1 and v[arm_b] == 0:
                b += 1
            elif v[arm_a] == 0 and v[arm_b] == 1:
                c += 1
    return {"b": b, "c": c, "p": round(binom_p(b, c), 6)}


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k] = round(adj, 6)
        prev = adj
    return out


def main():
    raw = read_jsonl(RAW)
    pert = [r for r in raw if r.get("scope") == "perturbed"]
    base = [r for r in raw if r.get("scope") == "base"]

    # per-pair results
    by_pair = defaultdict(dict)
    for r in pert:
        by_pair[r["pair_id"]][r["arm"]] = r
    pair_rows = []
    for pid, arms in sorted(by_pair.items(), key=lambda kv: (CLASSES.index(kv[1].get("M4", {}).get("class", CLASSES[0])), kv[0])):
        m1, m4, mr = arms.get("M1", {}), arms.get("M4", {}), arms.get("M4+rule", {})
        pair_rows.append({
            "pair_id": pid, "class": m4.get("class", ""), "base_qid": m4.get("base_qid", ""),
            "company": m4.get("company", ""), "perturbed_question": m4.get("question", ""),
            "M1_correct": m1.get("judge_correct", ""), "M1_answer": m1.get("answer", ""),
            "M1_reason": m1.get("judge_reason", ""),
            "M4_correct": m4.get("judge_correct", ""), "M4_answer": m4.get("answer", ""),
            "M4_reason": m4.get("judge_reason", ""),
            "M4rule_correct": mr.get("judge_correct", ""), "M4rule_answer": mr.get("answer", ""),
            "M4rule_reason": mr.get("judge_reason", ""),
            "rule_triggered": mr.get("rule_triggered", ""), "rule_changed": mr.get("rule_changed", ""),
            "rule_notes": mr.get("rule_notes", ""),
            "M4_answer_before_rule": mr.get("answer_before_rule", ""),
        })
    with io.open(OUT_PAIR, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)

    # overall
    overall = {"n_pairs": len(pair_rows), "arms": {}}
    for arm in ("M1", "M4", "M4+rule"):
        rate, ok, n = acc(pert, arm)
        overall["arms"][arm] = {"correct": ok, "n": n, "accuracy": round(rate, 4), "error_rate": round(1 - rate, 4)}
    y1 = [by_pair[p]["M1"]["judge_correct"] for p in by_pair]
    y4 = [by_pair[p]["M4"]["judge_correct"] for p in by_pair]
    yr = [by_pair[p]["M4+rule"]["judge_correct"] for p in by_pair]
    overall["m4_vs_m1"] = {"mcnemar": mcnemar(pert, "M1", "M4"),
                           "error_diff_B_minus_A_pp": round((1 - sum(y4) / len(y4) - (1 - sum(y1) / len(y1))) * 100, 2),
                           "bootstrap_error_diff_B_minus_A": boot_diff(y1, y4)}
    overall["m4rule_vs_m4"] = {"mcnemar": mcnemar(pert, "M4", "M4+rule"),
                               "error_diff_B_minus_A_pp": round((1 - sum(yr) / len(yr) - (1 - sum(y4) / len(y4))) * 100, 2),
                               "bootstrap_error_diff_B_minus_A": boot_diff(y4, yr)}

    # by perturbation type
    class_rows = []
    p_for_holm = {}
    for c in CLASSES:
        rows = [r for r in pert if r.get("class") == c]
        m1r, m1ok, n = acc(rows, "M1")
        m4r, m4ok, _ = acc(rows, "M4")
        mrr, mrok, _ = acc(rows, "M4+rule")
        _y1c = [r["judge_correct"] for r in rows if r["arm"] == "M1"]
        y4c = [r["judge_correct"] for r in rows if r["arm"] == "M4"]
        yrc = [r["judge_correct"] for r in rows if r["arm"] == "M4+rule"]
        mc41 = mcnemar(rows, "M1", "M4")
        mcr4 = mcnemar(rows, "M4", "M4+rule")
        p_for_holm[c] = mcr4["p"]
        class_rows.append({
            "class": c, "n": n,
            "M1_errors": n - m1ok, "M1_error_rate": round(1 - m1r, 4),
            "M4_errors": n - m4ok, "M4_error_rate": round(1 - m4r, 4),
            "M4rule_errors": n - mrok, "M4rule_error_rate": round(1 - mrr, 4),
            # difference in error rate (positive = the later arm errs more); acc() returns accuracy, so convert first
            "M1_error_minus_M4_error_pp": round(((1 - m1r) - (1 - m4r)) * 100, 2),
            "M4_error_minus_M4rule_error_pp": round(((1 - m4r) - (1 - mrr)) * 100, 2),
            "b_M4_vs_M1": mc41["b"], "c_M4_vs_M1": mc41["c"], "p_M4_vs_M1": mc41["p"],
            "b_M4rule_vs_M4": mcr4["b"], "c_M4rule_vs_M4": mcr4["c"], "p_M4rule_vs_M4": mcr4["p"],
            "bootstrap_error_diff_M4rule_minus_M4": boot_diff(y4c, yrc),
        })
    hp = holm(p_for_holm)
    for row in class_rows:
        row["holm_p_M4rule_vs_M4"] = hp[row["class"]]
    with io.open(OUT_CLASS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        w.writeheader()
        w.writerows(class_rows)

    # original questions: unique base_qid
    base_by_q = {}
    for r in base:
        if r["arm"] in ("M1", "M4"):
            base_by_q.setdefault(r["base_qid"], {})[r["arm"]] = r
    ob = {}
    for arm in ("M1", "M4", "M4+rule"):
        xs = []
        ref = 0
        for qid, d in base_by_q.items():
            r = d.get("M4" if arm == "M4+rule" else arm)
            if r:
                xs.append(r["judge_correct"])
                ref += 1 if (r.get("insufficient") or "证据不足" in (r.get("answer") or "")) else 0
        ob[arm] = {"n": len(xs), "correct": sum(xs), "accuracy": round(sum(xs) / len(xs), 4),
                   "error_rate": round(1 - sum(xs) / len(xs), 4), "refusal_rate": round(ref / len(xs), 4)}
    # base McNemar
    b41 = c41 = 0
    for qid, d in base_by_q.items():
        if "M1" in d and "M4" in d:
            if d["M1"]["judge_correct"] == 1 and d["M4"]["judge_correct"] == 0:
                b41 += 1
            elif d["M1"]["judge_correct"] == 0 and d["M4"]["judge_correct"] == 1:
                c41 += 1
    original = {"n_unique_base": len(base_by_q), "arms": ob,
                "M4_vs_M1": {"b": b41, "c": c41, "p": round(binom_p(b41, c41), 6)}}

    # rule triggers / corrections / false positives
    rule = {"triggered_rows": 0, "changed_rows": 0, "by_rule": defaultdict(lambda: {"triggered": 0, "changed": 0,
                                                                                    "corrected": 0, "misfire": 0,
                                                                                    "neutral": 0})}
    for pid, arms in by_pair.items():
        mr, m4 = arms.get("M4+rule"), arms.get("M4")
        if not mr:
            continue
        trig = [x for x in (mr.get("rule_triggered") or "").split("|") if x]
        if trig:
            rule["triggered_rows"] += 1
        if mr.get("rule_changed"):
            rule["changed_rows"] += 1
        for t in trig:
            z = rule["by_rule"][t]
            z["triggered"] += 1
            if mr.get("rule_changed"):
                z["changed"] += 1
            if m4 and mr:
                if m4["judge_correct"] == 0 and mr["judge_correct"] == 1:
                    z["corrected"] += 1
                elif m4["judge_correct"] == 1 and mr["judge_correct"] == 0:
                    z["misfire"] += 1
                else:
                    z["neutral"] += 1
    rule["by_rule"] = dict(rule["by_rule"])

    out = {"overall": overall, "by_class": class_rows, "holm": hp,
           "original": original, "rule": rule,
           "meta": {"raw": REL_RAW, "n_raw": len(raw), "seed": SEED,
                    "bootstrap_n": 10000,
                    "note": "main metric is the overall error rate over the 120 perturbed questions; within-type n=20 is exploratory; "
                 "original questions are counted over 114 unique base_qid"}}
    with io.open(OUT_TEST, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print(json.dumps({"overall": overall, "rule": rule,
                      "class_rates": [{k: r[k] for k in ("class", "M1_error_rate", "M4_error_rate",
                                                         "M4rule_error_rate", "p_M4rule_vs_M4")} for r in class_rows],
                      "original": original}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
