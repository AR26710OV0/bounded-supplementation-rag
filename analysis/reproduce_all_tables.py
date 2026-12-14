"""Rebuild Tables 2-6 of the JIS v10.0 manuscript from released artifacts.

Usage
-----
    python analysis/reproduce_all_tables.py

Everything is read from ``data/`` and ``results/``; nothing is re-run. For each
table the script prints a Markdown table, writes it to
``results/tables/tableN_*.csv`` and compares the recomputed values with
``expected/paper_tables_v10.json``.

Provenance of each column is reported explicitly:

* ``recomputed``  - derived from released per-question records.
* ``reference``   - copied from the manuscript because the underlying
                    per-question artifact is not part of the public release
                    (see docs/REPRODUCTION.md).
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e5_stress"))

import metrics  # noqa: E402
import analyze_stress  # noqa: E402

DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "tables")
EXPECTED = json.load(open(os.path.join(ROOT, "expected", "paper_tables_v10.json"), encoding="utf-8"))
TOL_PP = 0.051  # percentage points (covers display rounding)
TOL_RATIO = 0.0016

STRESS_MAP = {
    "主体替换": "subject substitution",
    "币种单位变更": "currency / unit change",
    "报告期间错位": "reporting-period shift",
    "预计与完成混淆": "planned vs completed",
    "方向反转与缺边": "direction reversal",
    "待审核状态": "pending-status oversight",
}

rows_for = {}
failures = []
notes = []


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def write_csv(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def check(label, got, want, kind="pp"):
    if got is None:
        failures.append("%s: recomputation unavailable (want %s)" % (label, want))
        return
    tol = {"pp": TOL_PP, "ratio": TOL_RATIO, "round": 0.006}[kind]
    if abs(got - want) > tol:
        failures.append("%s: got %s, paper %s" % (label, got, want))


def main():
    d03 = read_jsonl(os.path.join(DATA, "D03_questions.jsonl"))
    d04 = read_jsonl(os.path.join(DATA, "D04_gold_evidence.jsonl"))
    d09 = read_jsonl(os.path.join(DATA, "D09_predictions.jsonl"))
    d10 = read_jsonl(os.path.join(DATA, "D10_annotations.jsonl"))
    answerability = {q["question_id"]: q["answerability"] for q in d03}
    gold = {g["question_id"]: g for g in d04}

    last_ann, last_pred = {}, {}
    for r in d10:
        last_ann[(r["question_id"], r["method"], r.get("config", "config1"))] = r
    for r in d09:
        last_pred[(r["question_id"], r["method"], r.get("config", "config1"))] = r

    # ---------------- Table 2: retrieval ----------------
    pq = read_jsonl(os.path.join(RES, "e1", "per_question.jsonl"))
    methods = ["R1", "R2", "R3", "R4"]
    vals = {m: {"r5": [], "r10": [], "ndcg5": [], "grp": []} for m in methods}
    for row in pq:
        if answerability.get(row["question_id"]) == "insufficient":
            continue
        gs = gold[row["question_id"]]["gold_sets"]
        for m in methods:
            ids = row.get(m) or []
            vals[m]["r5"].append(metrics.recall_at_k(ids, gs, 5))
            vals[m]["r10"].append(metrics.recall_at_k(ids, gs, 10))
            vals[m]["ndcg5"].append(metrics.ndcg_at_k(ids, gs, 5))
            vals[m]["grp"].append(metrics.group_hit(ids, gs, 5))
    t2 = []
    for m, ref in zip(methods, EXPECTED["table2_retrieval"]):
        got = [round(metrics.macro(vals[m][k]), 3) for k in ("r5", "r10", "ndcg5", "grp")]
        t2.append([ref["method"]] + got)
        for key, g in zip(("recall5", "recall10", "ndcg5", "group_hit5"), got):
            check("Table 2 %s %s" % (ref["method"], key), g * 100, ref[key] * 100)
    rows_for["table2"] = (["Method", "Recall@5", "Recall@10", "nDCG@5", "Full-group hit@5"], t2)

    # ---------------- Table 3: main results ----------------
    t3 = []
    for ref in EXPECTED["table3_main"]:
        m = ref["method"]
        keys = [k for k in last_ann if k[1] == m and k[2] == "config1"
                and answerability.get(k[0]) != "insufficient"]
        if m in ("M1+",) or not keys:
            t3.append([m, ref["eacc"], ref["errins"], ref["citation"],
                       ref["clue_p"], ref["clue_r"], ref["clue_f1"],
                       "reference (per-question run not in release)"])
            continue
        ok = sum(1 for k in keys if last_ann[k].get("correct")
                 and last_ann[k].get("supported") is not False)
        eacc = 100.0 * ok / len(keys)
        ins = [k for k in last_ann if k[1] == m and k[2] == "config1"
               and answerability.get(k[0]) == "insufficient"]
        errins = 100.0 * sum(1 for k in ins if last_ann[k].get("substantive")) / len(ins) if ins else None
        sup = []
        for k in keys:
            p = last_pred.get(k)
            if p and p.get("findings"):
                sup.append(1 if last_ann[k].get("supported") else 0)
        cit = 100.0 * sum(sup) / len(sup) if sup else None
        t3.append([m, round(eacc, 1), round(errins, 1) if errins is not None else None,
                   round(cit, 1) if cit is not None else None,
                   ref["clue_p"], ref["clue_r"], ref["clue_f1"],
                   "EAcc/ErrIns/citation recomputed; clue reference"])
        check("Table 3 %s EAcc" % m, eacc, ref["eacc"])
        check("Table 3 %s ErrIns" % m, errins, ref["errins"])
        check("Table 3 %s citation" % m, cit, ref["citation"])
        notes.append("Table 3 %s: citation denominator n=%d" % (m, len(sup)))
    rows_for["table3"] = (["Method", "EAcc %", "ErrIns %", "Citation support %",
                           "Clue P %", "Clue R %", "Clue F1", "Provenance"], t3)

    # ---------------- Table 4: budget ----------------
    t4 = []
    for ref, m in zip(EXPECTED["table4_budget"], ("M1", "M4_b1", "M4")):
        ks = [k for k in last_ann if k[1] == m and k[2] == "config1"
              and answerability.get(k[0]) != "insufficient"]
        ok = sum(1 for k in ks if last_ann[k].get("correct") and last_ann[k].get("supported") is not False)
        eacc = 100.0 * ok / len(ks)
        allk = [k for k in last_pred if k[1] == m and k[2] == "config1"]
        rounds = sum(len(last_pred[k]["trace"].get("rounds", [])) for k in allk) / len(allk)
        calls = sum(last_pred[k]["trace"].get("calls", 0) for k in allk) / len(allk)
        ins = [k for k in last_ann if k[1] == m and k[2] == "config1"
               and answerability.get(k[0]) == "insufficient"]
        errins = 100.0 * sum(1 for k in ins if last_ann[k].get("substantive")) / len(ins) if ins else None
        t4.append([ref["budget"], round(eacc, 1), round(errins, 1) if errins is not None else None,
                   round(rounds, 2), round(calls, 2),
                   ref["interface_calls"], "interface calls: reference"])
        check("Table 4 %s EAcc" % m, eacc, ref["eacc"])
        check("Table 4 %s ErrIns" % m, errins, ref["errins"])
        check("Table 4 %s rounds" % m, rounds, ref["rounds"], kind="round")
        notes.append("Table 4 %s: generation calls/question = %.2f" % (m, calls))
    rows_for["table4"] = (["Budget", "EAcc %", "ErrIns %", "Answer rounds", "Generation calls",
                           "Interface calls (paper)", "Provenance"], t4)

    # ---------------- Table 5: stress ----------------
    ann5 = read_jsonl(os.path.join(RES, "e5", "annotations.jsonl"))
    t5 = []
    for ref in EXPECTED["table5_stress"]:
        zh = [k for k, v in STRESS_MAP.items() if v == ref["type"]][0]
        cell = [ref["type"]]
        for arm, want in (("M1", ref["m1"]), ("M4", ref["m4"])):
            rs = [r for r in ann5 if r.get("type") == zh and r.get("method") == arm]
            if rs and "error" in rs[0]:
                err = 100.0 * sum(1 for r in rs if r.get("error")) / len(rs)
            else:
                err = 100.0 * sum(1 for r in rs if not r.get("correct")) / len(rs) if rs else None
            cell.append(round(err, 0) if err is not None else None)
            check("Table 5 %s %s" % (ref["type"], arm), err, want)
        t5.append(cell)
    para5 = analyze_stress.compute_paraphrase(ann5, read_jsonl(os.path.join(RES, "e5", "predictions.jsonl")),
                                             read_jsonl(os.path.join(DATA, "D10_annotations.jsonl")))["para"]
    flip = [round(100 * para5[a]["flip_rate"], 1) for a in ("M1", "M4")]
    check("Table 5 paraphrase M1", flip[0], EXPECTED["table5_paraphrase"]["m1"])
    check("Table 5 paraphrase M4", flip[1], EXPECTED["table5_paraphrase"]["m4"])
    notes.append("Table 5 paraphrase: M1 %d/45, M4 %d/45 (correct-label flips recomputed)"
                 % (para5["M1"]["changed"], para5["M4"]["changed"]))
    rows_for["table5"] = (["Perturbation type", "M1 error %", "M4 error %"], t5)

    # ---------------- Table 6: expansion ----------------
    # full-group@k = share of questions whose required pages all appear among the
    # top-k retrieved pages, which is equivalent to recall@k == 1. Computed here from
    # the v10.1 per-question records. The v10.0 evaluation reused the top-10 page set
    # for both columns, so its @5 column was in fact an @10 value; do not recompute
    # this table from results/ext/expansion_*.json.
    per_q_path = os.path.join(RES, "ext", "expansion_eval_v3_per_question.csv")
    with open(per_q_path, encoding="utf-8-sig", newline="") as fh:
        per_q = list(csv.DictReader(fh))

    def _truthy(v):
        return str(v).strip().lower() in ("true", "1", "yes")

    def _layer(rows):
        n = len(rows)
        r5 = sum(float(r["recall5"]) for r in rows) / n
        r10 = sum(float(r["recall10"]) for r in rows) / n
        f5 = 100.0 * sum(1 for r in rows if _truthy(r["full5"])) / n
        f10 = 100.0 * sum(1 for r in rows if _truthy(r["full10"])) / n
        return n, r5, r10, f5, f10

    t6 = []
    for ds in ("144", "125"):
        dsub = [r for r in per_q if r["dataset"] == ds]
        ref = EXPECTED["table6_expansion"][ds]
        for split, key in (("All", "all"), ("MH", "MH"), ("XD", "XD")):
            sel = dsub if split == "All" else [r for r in dsub if r["subset"] == split]
            n, r5, r10, f5, f10 = _layer(sel)
            got = [round(r5, 3), round(r10, 3), round(f5, 1), round(f10, 1)]
            t6.append([ds, split, n] + got)
            for g, w in zip((r5, r10, f5, f10), ref[key]):
                check("Table 6 %s %s" % (ds, split), g, w, kind="ratio" if w <= 1 else "pp")
    rows_for["table6"] = (["Questions", "Split", "n", "Page Recall@5", "Page Recall@10",
                           "Full-page-group@5 %", "Full-page-group@10 %"], t6)
    notes.append("Table 6: full-group@k recomputed from "
                 "results/ext/expansion_eval_v3_per_question.csv using full-group@k == recall@k == 1.")

    # ---------------- emit ----------------
    os.makedirs(OUT, exist_ok=True)
    lines = ["# Reproduced tables (JIS v10.1)", "",
             "Generated by `analysis/reproduce_all_tables.py`. Tolerance: 0.05 pp / 0.0015 ratio.", ""]
    names = {"table2": "table2_retrieval.csv", "table3": "table3_main.csv",
             "table4": "table4_budget.csv", "table5": "table5_stress.csv",
             "table6": "table6_expansion.csv"}
    titles = {"table2": "Table 2 - Retrieval comparison", "table3": "Table 3 - Main results and ablations",
              "table4": "Table 4 - Answer budget", "table5": "Table 5 - Stress perturbations (30 pairs) and paraphrase consistency (45 pairs)",
              "table6": "Table 6 - Page-level expansion"}
    for key in ("table2", "table3", "table4", "table5", "table6"):
        header, body = rows_for[key]
        write_csv(names[key], header, body)
        lines += ["## " + titles[key], "", "| " + " | ".join(header) + " |",
                  "|" + "---|" * len(header)]
        for r in body:
            lines.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
        lines.append("")
    lines += ["## Verification", ""] + ["- " + n for n in notes] + [""]
    if failures:
        lines += ["- FAIL: " + f for f in failures]
    else:
        lines.append("**All recomputable cells match the manuscript within tolerance.**")
    path_md = os.path.join(OUT, "verification.md")
    open(path_md, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwrote", path_md)


if __name__ == "__main__":
    main()

