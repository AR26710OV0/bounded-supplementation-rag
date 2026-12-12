# -*- coding: utf-8 -*-
"""E5 evaluation: recompute the 30-pair stress table (Table 5) and the 45-pair
paraphrase consistency result.

The released records cover 75 pairs: 45 synonymous paraphrases and 30 stress
pairs (six perturbation types x 5 pairs). Each pair is answered by M1 and M4,
which gives 150 judged records.

`results/e5/annotations.jsonl` stores one row per (variant_id, method):
  - paraphrase rows: `correct`, `supported`, `substantive`
  - stress rows:     `error` (True = the perturbation fooled the model)

This script recomputes the six-type error rates and both paraphrase flip rates
for M1 and M4, compares them with the frozen `results/e5/summary.json`, and
writes `results/e5/table5_recomputed.csv`,
`results/e5/table5_paraphrase_recomputed.csv` and
`results/e5/summary_recomputed.json`.

The paraphrase flip rate is recomputed from the released `correct` labels:
for each of the 45 paraphrase pairs, the variant label is compared with the
label of its original question in `data/D10_annotations.jsonl` (config 1).
A flip means the correctness judgment changes between the original question
and its paraphrase. This reproduces 5/45 for M1 and 6/45 for M4.
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
E5 = os.path.join(ROOT, "results", "e5")
ANN = os.path.join(E5, "annotations.jsonl")
PRED = os.path.join(E5, "predictions.jsonl")
SUM = os.path.join(E5, "summary.json")
D10 = os.path.join(ROOT, "data", "D10_annotations.jsonl")
OUT_CSV = os.path.join(E5, "table5_recomputed.csv")
OUT_PARA_CSV = os.path.join(E5, "table5_paraphrase_recomputed.csv")
OUT_JSON = os.path.join(E5, "summary_recomputed.json")

TYPES = ["主体替换", "币种单位变更", "报告期间错位", "预计与完成混淆", "方向反转与缺边", "待审核状态"]
METHODS = ["M1", "M4"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_paraphrase(ann, pred, d10):
    """Recompute the 45-pair paraphrase flip rates from released labels.

    A flip means the ``correct`` label of a paraphrase differs from the
    ``correct`` label of its original question at config 1.
    """
    original = {
        (r.get("question_id"), r.get("method")): r
        for r in d10
        if str(r.get("config")) == "config1"
    }
    variant_to_question = {
        r["variant_id"]: r.get("orig_qid")
        for r in pred
        if r.get("type") == "同义改写"
    }
    para = [r for r in ann if r["type"] == "同义改写"]
    assert len(para) == 90, "expected 90 paraphrase annotations, got %d" % len(para)
    out = {}
    for m in METHODS:
        sub = [r for r in para if r["method"] == m]
        assert len(sub) == 45, (m, len(sub))
        changed = 0
        missing = 0
        for r in sub:
            qid = variant_to_question.get(r["variant_id"])
            original_row = original.get((qid, m))
            if original_row is None:
                missing += 1
                continue
            if bool(original_row.get("correct")) != bool(r.get("correct")):
                changed += 1
        assert missing == 0, (m, missing)
        out[m] = {
            "pairs": len(sub),
            "changed": changed,
            "flip_rate": changed / len(sub),
            "definition": "correct-label change vs original question at config 1",
        }
    return {"para": out}


def main():
    ann = read_jsonl(ANN)
    pred = read_jsonl(PRED)
    d10 = read_jsonl(D10)
    frozen = json.load(open(SUM, encoding="utf-8"))

    assert len(ann) == 150, "expected 150 annotations, got %d" % len(ann)
    assert len(pred) == 150, "expected 150 predictions, got %d" % len(pred)
    keys_ann = {(r["variant_id"], r["method"]) for r in ann}
    keys_pred = {(r["variant_id"], r["method"]) for r in pred}
    assert keys_ann == keys_pred, "annotation/prediction keys differ"

    stress = [r for r in ann if r["type"] != "同义改写"]
    para = [r for r in ann if r["type"] == "同义改写"]
    assert len(stress) == 60 and len(para) == 90

    rows = []
    recomputed = {"para": {}, "stress": {}}
    for t in TYPES:
        for m in METHODS:
            sub = [r for r in stress if r["type"] == t and r["method"] == m]
            assert len(sub) == 5, (t, m, len(sub))
            err = sum(1 for r in sub if r.get("error")) / len(sub)
            ref = frozen["stress"][t][m]["err_rate"]
            assert abs(err - ref) < 1e-9, (t, m, err, ref)
            rows.append([t, "%.1f" % (err * 100), "%.1f" % (ref * 100)])
            recomputed["stress"].setdefault(t, {})[m] = {"n": len(sub), "err_rate": err}

    para_recomputed = compute_paraphrase(ann, pred, d10)["para"]
    para_rows = []
    for m in METHODS:
        p = para_recomputed[m]
        ref = frozen["para"][m]
        assert p["changed"] == ref["changed"], (m, p["changed"], ref["changed"])
        assert round(p["flip_rate"], 4) == round(ref["flip_rate"], 4), (m, p["flip_rate"], ref["flip_rate"])
        recomputed["para"][m] = p
        para_rows.append([m, p["pairs"], p["changed"], "%.1f" % (p["flip_rate"] * 100),
                          ref["changed"], "%.1f" % (ref["flip_rate"] * 100)])

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Perturbation type", "M1 error % (recomputed)", "M1 error % (paper)",
                    "M4 error % (recomputed)", "M4 error % (paper)"])
        for t in TYPES:
            w.writerow([t,
                        rows[TYPES.index(t) * 2][1], rows[TYPES.index(t) * 2][2],
                        rows[TYPES.index(t) * 2 + 1][1], rows[TYPES.index(t) * 2 + 1][2]])

    with open(OUT_PARA_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "Pairs", "Changed", "Flip rate % (recomputed)",
                    "Changed (paper)", "Flip rate % (paper)"])
        for row in para_rows:
            w.writerow(row)

    json.dump(recomputed, open(OUT_JSON, "w", encoding="utf-8", newline="\n"),
              ensure_ascii=False, indent=2)

    print("Table 5 - stress perturbations (30 pairs, 6 types x 5)")
    print("%-18s %8s %8s" % ("type", "M1 err%", "M4 err%"))
    for t in TYPES:
        print("%-18s %8.1f %8.1f" % (t, recomputed["stress"][t]["M1"]["err_rate"] * 100,
                                     recomputed["stress"][t]["M4"]["err_rate"] * 100))
    print("\nParaphrase consistency (45 pairs, correct-label flip vs original)")
    print("%-4s %6s %8s %10s" % ("arm", "pairs", "changed", "flip%"))
    for m in METHODS:
        p = recomputed["para"][m]
        print("%-4s %6d %8d %10.1f" % (m, p["pairs"], p["changed"], p["flip_rate"] * 100))
    print("\nAll 12 stress cells and both paraphrase flip rates match results/e5/summary.json.")
    print("wrote", OUT_CSV)
    print("wrote", OUT_PARA_CSV)
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
