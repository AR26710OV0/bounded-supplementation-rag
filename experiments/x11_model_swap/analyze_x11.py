# -*- coding: utf-8 -*-
"""X11 summary: EAcc and layers for the three arms, citation support under both definitions, interface calls,
and the cross-model comparison.

The definitions below are the ones frozen for the manuscript.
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
RES = os.path.join(ROOT, "results", "x11")
RAW = os.path.join(RES, "raw_per_question_llama31.jsonl")
REL_RAW = os.path.relpath(RAW, ROOT).replace(os.sep, "/")
X3RAW = os.path.join(ROOT, "results", "x3", "raw_per_question.jsonl")
DATA = os.path.join(ROOT, "data")
SEED = 20261209
BOOT = 10000
ARMS = ["M1+", "M2", "M4"]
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
    rnd = random.Random(seed)
    diffs, m = [], len(pairs)
    for _ in range(n):
        s = 0.0
        for _ in range(m):
            a, b = pairs[rnd.randrange(m)]
            s += (b - a)
        diffs.append(s / m)
    diffs.sort()
    return sum(diffs) / n, [diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]]


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        v = min(1.0, max(prev, (m - i) * p))
        out[k] = round(v, 6)
        prev = v
    return out


def load_gold():
    d02 = read_jsonl(os.path.join(DATA, "D02_passages.jsonl"))
    d04 = read_jsonl(os.path.join(DATA, "D04_gold_evidence.jsonl"))
    by_id = {p["passage_id"]: p for p in d02}
    gold = {g["question_id"]: g for g in d04}
    by_doc = defaultdict(list)
    for p in d02:
        try:
            by_doc[p.get("doc_id")].append((int(p.get("page")), p["passage_id"]))
        except (TypeError, ValueError):
            by_doc[p.get("doc_id")].append((None, p["passage_id"]))
    return by_id, gold, by_doc


def support_sets(gold, qid, by_id, by_doc):
    """Return (gold passages, acceptable adjacent-page passages of the same document)."""
    g = gold.get(qid) or {}
    gold_pids = []
    for grp in (g.get("gold_sets") or {}).get("sufficient") or []:
        gold_pids.extend(grp)
    gold_pids = [p for p in gold_pids if p in by_id]
    ok = set()
    for pid in gold_pids:
        p = by_id[pid]
        doc, pg = p.get("doc_id"), p.get("page")
        try:
            pg = int(pg)
        except (TypeError, ValueError):
            pg = None
        for other_pg, q in by_doc.get(doc, []):
            if pg is None or other_pg is None or abs(other_pg - pg) <= 1:
                ok.add(q)
    return set(gold_pids), ok


def main():
    rows = read_jsonl(RAW)
    byq = defaultdict(dict)
    meta = {}
    for r in rows:
        byq[r["question_id"]][r["arm"]] = r
        meta[r["question_id"]] = r
    qids = sorted(byq)
    complete = [q for q in qids if all(a in byq[q] for a in ARMS)]
    print("records %d / questions %d / all three arms %d" % (len(rows), len(qids), len(complete)))

    by_id, gold, by_doc = load_gold()
    sup = {q: support_sets(gold, q, by_id, by_doc) for q in complete}

    # ---- per-question CSV ----
    cols = ["question_id", "company_id", "answerability", "task_type", "question"]
    for a in ARMS:
        cols += ["%s_eacc" % a, "%s_calls" % a, "%s_rounds" % a, "%s_findings" % a,
                 "%s_rejected" % a, "%s_cited" % a, "%s_support" % a,
                 "%s_insufficient" % a, "%s_judge_reason" % a, "%s_answer" % a]
    pq = os.path.join(RES, "per_question.csv")
    with io.open(pq, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for q in complete:
            base = byq[q]["M1+"]
            row = [q, base["company_id"], base["answerability"], base.get("task_type", ""),
                   base["question"]]
            gold_pids, ok = sup[q]
            for a in ARMS:
                r = byq[q][a]
                cited = set(r.get("cited_pids") or [])
                if r["answerability"] == "insufficient" or not r["n_findings"]:
                    tag = "NA"
                elif not cited:
                    tag = "no-citation"
                elif cited <= gold_pids:
                    tag = "strict-pass"
                elif cited <= ok:
                    tag = "loose-pass"
                else:
                    tag = "out-of-scope"
                row += [r["eacc"], r["calls"], r["rounds"], r["n_findings"], r["n_rejected"],
                        len(cited), tag, int(bool(r["insufficient"])), r["judge_reason"],
                        (r["answer"] or "")[:300]]
            w.writerow(row)
    print("wrote", pq)

    # ---- layers + citation support ----
    def agg(seg, arm):
        s = [byq[q][arm] for q in seg]
        n = len(s)
        gold_pids_n = st_n = any_n = loose_n = 0
        off = 0
        calls = defaultdict(int)
        for q in seg:
            r = byq[q][arm]
            calls[r["calls"]] += 1
            if r["answerability"] == "insufficient" or not r["n_findings"]:
                continue
            cited = set(r.get("cited_pids") or [])
            gold_pids, ok = sup[q]
            gold_pids_n += 1
            if not cited:
                continue
            if cited <= gold_pids:
                st_n += 1
            if cited <= ok:
                loose_n += 1
            else:
                off += 1
            if cited & gold_pids:
                any_n += 1
        return {
            "n": n, "eacc": round(sum(x["eacc"] for x in s) / n, 4),
            "refusal_rate": round(sum(1 for x in s if x["insufficient"]) / n, 4),
            "parse_fail_rate": round(sum(1 for x in s if x["parse_fail"]) / n, 4),
            "mean_calls": round(sum(x["calls"] for x in s) / n, 2),
            "calls_dist": dict(sorted(calls.items())),
            "mean_rounds": round(sum(x["rounds"] for x in s) / n, 2),
            "mean_findings": round(sum(x["n_findings"] for x in s) / n, 2),
            "mean_rejected": round(sum(x["n_rejected"] for x in s) / n, 2),
            "mean_ctx_n": round(sum(x["ctx_n"] for x in s) / n, 2),
            "mean_latency_s": round(sum(x["latency_s"] for x in s) / n, 1),
            "citation_denom": gold_pids_n,
            "support_loose": round(loose_n / gold_pids_n, 4) if gold_pids_n else None,
            "support_strict": round(st_n / gold_pids_n, 4) if gold_pids_n else None,
            "support_any_hit": round(any_n / gold_pids_n, 4) if gold_pids_n else None,
            "cited_off_target": off,
            "stop_reasons": dict(sorted(
                defaultdict(int, {k: sum(1 for q in seg if byq[q][arm]["stop_reason"] == k)
                                  for k in {byq[q][arm]["stop_reason"] for q in seg}}).items())),
        }

    layer_csv = os.path.join(RES, "by_layer.csv")
    overall, layers = {}, {}
    with io.open(layer_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "layer_cn", "arm", "n", "eacc", "support_loose", "support_strict",
                    "support_any_hit", "citation_denom", "refusal_rate", "mean_calls",
                    "mean_rounds", "mean_findings", "mean_rejected", "parse_fail_rate",
                    "mean_latency_s"])
        for layer in ["ALL"] + LAYERS:
            seg = complete if layer == "ALL" else [q for q in complete
                                                   if meta[q]["answerability"] == layer]
            if not seg:
                continue
            for a in ARMS:
                s = agg(seg, a)
                (overall if layer == "ALL" else layers.setdefault(layer, {}))[a] = s
                w.writerow([layer, "overall" if layer == "ALL" else LNAME[layer], a, s["n"],
                            s["eacc"], s["support_loose"], s["support_strict"],
                            s["support_any_hit"], s["citation_denom"], s["refusal_rate"],
                            s["mean_calls"], s["mean_rounds"], s["mean_findings"],
                            s["mean_rejected"], s["parse_fail_rate"], s["mean_latency_s"]])
    print("wrote", layer_csv)

    # ---- within-model paired tests ----
    def compare(seg, a, b):
        pairs = [(byq[q][a]["eacc"], byq[q][b]["eacc"]) for q in seg]
        b01 = sum(1 for x, y in pairs if x == 0 and y == 1)
        c10 = sum(1 for x, y in pairs if x == 1 and y == 0)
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
    for name, a, b in [("M2_minus_M1+", "M1+", "M2"),
                       ("M4_minus_M1+", "M1+", "M4"),
                       ("M4_minus_M2", "M2", "M4")]:
        main_cmp[name] = compare(complete, a, b)
    hp = holm({k: v["mcnemar"]["p"] for k, v in main_cmp.items()})
    for k, v in main_cmp.items():
        v["holm_p"] = hp[k]

    layer_cmp = {}
    for layer in LAYERS:
        seg = [q for q in complete if meta[q]["answerability"] == layer]
        if len(seg) < 5:
            continue
        layer_cmp[LNAME[layer]] = {n: compare(seg, a, b) for n, a, b in
                                   [("M4_minus_M1+", "M1+", "M4"),
                                    ("M2_minus_M1+", "M1+", "M2")]}

    # ---- cross-model comparison (same question, same arm) ----
    cross = {}
    if os.path.exists(X3RAW):
        x3 = defaultdict(dict)
        for r in read_jsonl(X3RAW):
            x3[r["question_id"]][r["arm"]] = r
        pairs_def = [("M1+", "M1+_fused"), ("M4", "M4_fused")]
        for mine, theirs in pairs_def:
            qs = [q for q in complete if q in x3 and theirs in x3[q]]
            pa = [(byq[q][mine]["eacc"], x3[q][theirs]["eacc"]) for q in qs]
            b01 = sum(1 for x, y in pa if x == 0 and y == 1)
            c10 = sum(1 for x, y in pa if x == 1 and y == 0)
            p, b_, c_ = mcnemar(b01, c10)
            mean, ci = boot_diff(pa)
            ea = sum(x for x, _ in pa) / len(pa)
            eb = sum(y for _, y in pa) / len(pa)
            cross["%s_llama31_vs_%s_qwen3_8b" % (mine, theirs)] = {
                "n": len(pa), "eacc_llama31": round(ea, 4), "eacc_qwen3_8b": round(eb, 4),
                "diff_qwen_minus_llama_pp": round((eb - ea) * 100, 2),
                "mcnemar": {"only_llama_correct": b_, "only_qwen_correct": c_,
                            "p": round(p, 6)},
                "bootstrap": {"mean": round(mean, 4),
                              "ci95": [round(ci[0], 4), round(ci[1], 4)]}}
    else:
        cross["note"] = "X3 raw jsonl not found; cross-model comparison skipped"

    # ---- as in the manuscript: EAcc over the 227 answerable questions (denominator of Table 3) ----
    q227 = [q for q in complete if meta[q]["answerability"] != "insufficient"]
    e227 = {}
    for a in ARMS:
        s = [byq[q][a]["eacc"] for q in q227]
        e227[a] = {"n": len(s), "correct": sum(s), "eacc": round(sum(s) / len(s), 4)}
    cmp227 = {}
    for name, a, b in [("M4_minus_M1+", "M1+", "M4"), ("M2_minus_M1+", "M1+", "M2"),
                       ("M4_minus_M2", "M2", "M4")]:
        pairs = [(byq[q][a]["eacc"], byq[q][b]["eacc"]) for q in q227]
        b01 = sum(1 for x, y in pairs if x == 0 and y == 1)
        c10 = sum(1 for x, y in pairs if x == 1 and y == 0)
        p, b_, c_ = mcnemar(b01, c10)
        mean, ci = boot_diff(pairs)
        cmp227[name] = {"n": len(pairs), "diff_pp": round(
            (sum(y for _, y in pairs) - sum(x for x, _ in pairs)) / len(pairs) * 100, 2),
            "p": round(p, 6), "b_only_B": b_, "c_only_A": c_,
            "ci95": [round(ci[0], 4), round(ci[1], 4)]}

    # ---- failure profile ----
    def fail_profile(arm):
        s = [byq[q][arm] for q in complete]
        return {"eacc": round(sum(x["eacc"] for x in s) / len(s), 4),
                "refusal": sum(1 for x in s if x["insufficient"]),
                "rejected_all": sum(1 for x in s if x["n_findings"] == 0 and x["n_rejected"] > 0),
                "answered_wrong": sum(1 for x in s if not x["eacc"] and not x["insufficient"]),
                "empty_ctx": sum(1 for x in s if x["ctx_n"] == 0),
                "gold_miss": sum(1 for x in s if x["gold_hit"] == 0 and x["gold_n"] > 0),
                "parse_fail": sum(1 for x in s if x["parse_fail"])}

    out = {"meta": {"raw": REL_RAW, "n_rows": len(rows), "n_questions": len(complete),
                    "model": "llama3.1:8b", "judge": "qwen3:8b", "seed": SEED,
                    "bootstrap_n": BOOT,
                    "support_definition": "loose = every citation falls in gold sufficient passages or adjacent pages of the same document; "
                                          "strict = every citation hits a gold sufficient passage; "
                                          "denominator: answerability != insufficient and findings > 0"},
           "overall": overall, "layers": layers, "main_comparisons": main_cmp,
           "layer_comparisons": layer_cmp, "cross_model": cross,
           "eacc_227_answerable": {"arms": e227, "comparisons": cmp227,
                                   "note": "same definition as Table 3: only the 227 answerable questions (initial+supplement) "
                                           "enter EAcc; the 45 insufficient-evidence questions are excluded"},
           "fail_profile": {a: fail_profile(a) for a in ARMS}}
    pc = os.path.join(RES, "paired_tests.json")
    json.dump(out, io.open(pc, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", pc)
    print(json.dumps(overall, ensure_ascii=False, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "bootstrap_diff_B_minus_A"}
                      for k, v in main_cmp.items()}, ensure_ascii=False, indent=1))
    print(json.dumps(cross, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
