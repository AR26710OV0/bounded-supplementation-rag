# -*- coding: utf-8 -*-
"""Summarise the three X1 question sets: merge the per-question CSVs into a table that can be pasted into the conclusions."""
import argparse
import csv
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, "results", "x1")


def read_json(path):
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="filename suffix, e.g. d50")
    args = ap.parse_args()
    suffix = ("_" + args.tag) if args.tag else ""
    datasets = ["272", "144", "125"]
    summaries = {}
    all_rows = []
    for ds in datasets:
        prefix = os.path.join(RESULTS, "x1_%s_test%s" % (ds, suffix))
        csv_path = prefix + "_per_question.csv"
        json_path = prefix + "_summary.json"
        if not os.path.exists(json_path):
            print("[skip]", ds, "missing", json_path)
            continue
        summaries[ds] = read_json(json_path)
        with io.open(csv_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                r["dataset"] = ds
                all_rows.append(r)

    out_csv = os.path.join(RESULTS, "x1_all_datasets_per_question%s.csv" % suffix)
    if all_rows:
        fields = ["dataset"] + [k for k in all_rows[0].keys() if k != "dataset"]
        with io.open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)

    lines = []
    lines.append("# X1 summary over the three question sets (auto-generated)\n")
    lines.append("| Question set | n (with gold) | A pooled FullHit@5 | B pooled+rerank FullHit@5 | delta pp | improved b | worsened c | McNemar p | 95% CI (pp) | pool ceiling |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for ds in datasets:
        s = summaries.get(ds)
        if not s:
            continue
        a = s["arms"]["a"]["full_hit5"]
        b = s["arms"]["b"]["full_hit5"]
        fl = s["flips"]
        ci = s["bootstrap_95ci_delta_pp"]
        lines.append("| %s | %d | %.1f | %.1f | %+.1f | %d | %d | %.4f | [%s, %s] | %.1f |" % (
            ds, s["n_answerable"], a, b, fl["delta_pp"], fl["improved_b_only"], fl["regressed_a_only"],
            s["mcnemar_exact_p"], ci[0], ci[1], s["pool_full_hit"]))
    lines.append("")
    for ds in datasets:
        s = summaries.get(ds)
        if not s:
            continue
        lines.append("## %s questions\n" % ds)
        lines.append("- sample: all=%d, with gold=%d, insufficient=%d" % (s["n_all"], s["n_answerable"], s["n_insufficient"]))
        lines.append("- A：FullHit@5=%.1f%%，PageRecall@5=%.1f%%，MRR@5=%.4f" % (
            s["arms"]["a"]["full_hit5"], s["arms"]["a"]["page_recall5"], s["arms"]["a"]["mrr5"]))
        lines.append("- B：FullHit@5=%.1f%%，PageRecall@5=%.1f%%，MRR@5=%.4f" % (
            s["arms"]["b"]["full_hit5"], s["arms"]["b"]["page_recall5"], s["arms"]["b"]["mrr5"]))
        lines.append("- flips: B only %d, A only %d, both hit %d, both miss %d" % (
            s["flips"]["improved_b_only"], s["flips"]["regressed_a_only"], s["flips"]["both_hit"], s["flips"]["both_miss"]))
        lines.append("- pool ceiling: %.1f%%" % s["pool_full_hit"])
        lines.append("")
    out_md = os.path.join(RESULTS, "x1_all_datasets_summary%s.md" % suffix)
    with io.open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("[wrote]", out_csv, out_md)
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()


