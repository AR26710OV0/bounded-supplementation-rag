#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent check of Table 6 "full-page-group@k".

Why this file exists
--------------------
The v1.0 release computed the ``@5`` column of Table 6 from an artifact whose
"full group" field had been produced with the top-10 set, so ``@5`` and ``@10``
always coincided (41.0% / 41.0% in v10.0). The v10.1 manuscript fixes the ``@5``
column (25.0% on the 144-question set) but the released per-question files still
do not reproduce every cell of the table.

This script does one thing only: from the released per-question CSVs it computes

    Recall@5, Recall@10,
    full-page-group@5, full-page-group@10

for 144 and 125 questions, All / MH / XD, and prints them next to the v10.1
values. It never writes into ``results/tables`` and never touches
``expected/paper_tables_v10.json``, so running it cannot silently change what
the release claims to reproduce.

Definition used (checklist v10.1): a question counts as a full-page-group hit at
k when *all* of its required pages appear among the top-k retrieved pages.

Usage:
    python analysis/check_table6_fullpage_group.py
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

# v10.1 manuscript, Table 6
V101 = {
    "144": {"All": (0.565, 0.668, 25.0, 41.0),
            "MH": (0.558, 0.643, 26.2, 37.4),
            "XD": (0.586, 0.739, 21.6, 51.4)},
    "125": {"All": (0.601, 0.692, 36.0, 48.0),
            "MH": (0.610, 0.693, 39.5, 50.0),
            "XD": (0.588, 0.690, 30.6, 44.9)},
}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def pages(field):
    return [p for p in (field or "").split(";") if p]


def mean(vals):
    return sum(vals) / len(vals) if vals else float("nan")


def block(rows):
    rec5, rec10, full5, full10 = [], [], [], []
    for r in rows:
        gold = set(pages(r["gold_pages"]))
        pool = pages(r["pool_pages"])
        top5, top10 = set(pool[:5]), set(pool[:10])
        rec5.append(len(gold & top5) / len(gold))
        rec10.append(len(gold & top10) / len(gold))
        full5.append(1.0 if gold <= top5 else 0.0)
        full10.append(1.0 if gold <= top10 else 0.0)
    return (mean(rec5), mean(rec10), 100 * mean(full5), 100 * mean(full10), len(rows))


def split_of(qid):
    parts = qid.split("-")
    return parts[1] if len(parts) > 1 else "?"


def main():
    worst = 0.0
    lines = ["| set | split | n | R@5 (calc / paper) | R@10 (calc / paper) | full@5 (calc / paper) | full@10 (calc / paper) |",
             "|---|---|---:|---|---|---|---|"]
    for ds in ("144", "125"):
        path = os.path.join(RES, "x1", "x1_%s_test_d20_per_question.csv" % ds)
        rows = read_csv(path)
        groups = [("All", rows)] + [(s, [r for r in rows if split_of(r["qid"]) == s]) for s in ("MH", "XD")]
        for split, rs in groups:
            r5, r10, f5, f10, n = block(rs)
            p = V101[ds][split]
            lines.append("| %s | %s | %d | %.3f / %.3f | %.3f / %.3f | %.1f%% / %.1f%% | %.1f%% / %.1f%% |"
                         % (ds, split, n, r5, p[0], r10, p[1], f5, p[2], f10, p[3]))
            worst = max(worst, abs(f5 - p[2]), abs(f10 - p[3]))
    print("\n".join(lines))
    print("")
    print("Largest absolute gap in the two full-page-group columns: %.1f pp" % worst)
    print("Interpretation: cells printed as calc/paper above are the only evidence in the "
          "release for Table 6; where the two differ by more than 1 pp the released "
          "per-question file is not the artifact behind that manuscript cell.")
    return 0


if __name__ == "__main__":
    sys.exit(main())