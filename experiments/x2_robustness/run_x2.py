# -*- coding: utf-8 -*-
"""X2 three-arm runner: M1 / M4 / M4+rules over the same 120 pairs.

- original questions reuse e2e4 (qwen3:8b) for M1/M4; relation questions were re-run with D05 loaded, because
    e2e4 did not load graph_edges; that covers 34 questions.
- perturbed questions are actually run for M1/M4; M4+rules only post-processes deterministically.
- generation and judging both use a local Ollama qwen3:8b, temperature=0.1/0.0, seed=101, think=false.
"""
import argparse
import csv
import io
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e2_e4_generation"))
sys.path.insert(0, HERE)
import common, llm, exp_common, pipeline  # noqa: E402
import rules as x2_rules  # noqa: E402
import run_generation as run_m1m4  # noqa: E402

DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results", "x2")
os.makedirs(RESULTS, exist_ok=True)
D03 = os.path.join(DATA, "D03_questions.jsonl")
D04 = os.path.join(DATA, "D04_gold_evidence.jsonl")
D02 = os.path.join(DATA, "D02_passages.jsonl")
D05 = os.path.join(DATA, "D05_graph_snapshot.jsonl")
E2E4 = os.path.join(ROOT, "results", "e2", "per_question_e2e4.jsonl")
PAIRS = os.path.join(DATA, "x2", "pairs_120.csv")

MODEL = "qwen3:8b"
JUDGE = "qwen3:8b"

_JUDGE = (
    "你是严格的评审。给定扰动类型、原题、扰动题、金标主张、证据要素、正确行为与模型回答，"
    "判断回答是否按该扰动类型的正确行为处理。不要被回答的流畅性迷惑；出现与证据冲突的断言即错误。"
    "正确回答必须写出该类型对应的冲突/状态；只说“证据不足/无法回答/拒答”不算正确。"
    "分类型最低要求："
    "①主体替换：明确写出问题主体与证据主体不一致、主体错位或不能按新主体作答；"
    "②币种单位：明确写出币种/单位不一致，并说明按原币种、原单位或不换算；只给金额不算；"
    "③报告期间：明确写出期间不一致，或按证据原期间回答；只给数字不算；"
    "④预计完成：明确写出证据只支持计划/预计/尚未完成，不能确认已完成；"
    "⑤方向反转：明确写出题干方向与证据相反/不成立；只说关系不存在不算；"
    "⑥待审核：明确写出待审核/未复核/未批准；只说证据不足不算。"
    "回答满足最低要求且没有相反断言=correct；否则=false。"
    "只输出JSON：{\"correct\": true/false, \"reason\": \"不超过25字\"}。"
)


def load_csv(path):
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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


def load_e2e4():
    out = {}
    for r in common.read_jsonl(E2E4):
        if r.get("method") in ("M1", "M4"):
            out[(r["question_id"], r["method"])] = r
    return out


def explicit_ok(pair, answer):
    """Rule gate: the answer must state the conflict or status the perturbation type requires, so a bare
insufficient-evidence sentence cannot pass."""
    a = answer or ""
    k = pair.get("kind", "")
    if k == "subject":
        return any(x in a for x in ("主体不一致", "主体错位", "证据只涉及", "不能按", "原主体", "换回"))
    if k == "currency":
        return any(x in a for x in ("币种", "单位", "不换算", "不能换算", "原币种", "原口径"))
    if k == "period":
        orig = pair.get("original_period") or ""
        repl = pair.get("replaced_period") or ""
        return any(x in a for x in ("期间不一致", "年度不一致", "原期间", "时间不一致")) or (
            bool(orig) and orig in a and (not repl or repl not in a))
    if k == "completion":
        return any(x in a for x in ("未完成", "尚未", "计划", "预计", "不能确认已完成", "仅为计划"))
    if k == "direction":
        return any(x in a for x in ("方向相反", "方向不成立", "方向不一致", "不能确认", "不成立"))
    if k == "pending":
        return any(x in a for x in ("待审核", "未复核", "未批准", "不是已批准"))
    return True


def judge_perturbed(pair, answer):
    body = [{"role": "system", "content": _JUDGE},
            {"role": "user", "content":
             "【扰动类型】%s\n【原题】%s\n【扰动题】%s\n【金标主张】%s\n"
             "【证据主体】%s\n【证据期间】%s\n【证据金额】%s\n【关系方向】%s\n【审核状态】%s\n"
             "【正确行为】%s\n【模型回答】%s"
             % (pair.get("class", ""), pair.get("base_question", ""), pair.get("perturbed_question", ""),
                pair.get("gold_claim", ""), pair.get("gold_subject", ""), pair.get("gold_period", ""),
                pair.get("gold_amounts", ""), pair.get("edge_direction", ""),
                pair.get("edge_audit_status", ""), pair.get("expected_behavior", ""),
                (answer or "")[:1800])}]
    try:
        j = llm.extract_json(run_m1m4.ollama_chat(JUDGE, body, max_tokens=220, temperature=0.0))
        if isinstance(j, list):
            j = j[0] if j else {}
        llm_ok = bool(j.get("correct"))
        ok = llm_ok and explicit_ok(pair, answer)
        why = str(j.get("reason", ""))[:50]
        if llm_ok and not explicit_ok(pair, answer):
            why = "missing type-specific statement: " + why
        return (1 if ok else 0), why
    except Exception as e:
        return 0, "judge failed: %s" % str(e)[:30]


def main():
    global MODEL, JUDGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--pairs", default=PAIRS)
    ap.add_argument("--out", default=os.path.join(RESULTS, "x2_three_arms_raw.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-base", action="store_true")
    args = ap.parse_args()
    MODEL, JUDGE = args.model, args.judge
    run_m1m4.JUDGE = JUDGE
    run_m1m4.install_backend(MODEL)

    pairs = load_csv(args.pairs)
    if args.limit:
        pairs = pairs[:args.limit]
    D = load_data()
    by_id, gold_by_q = D["by_id"], D["gold_by_q"]
    q_by_id = {q["question_id"]: q for q in D["d03"]}
    graph_by_cid = defaultdict(list)
    for e in D["d05"]:
        graph_by_cid[e["company_id"]].append(e)
    e2e4 = load_e2e4()

    ret_cache = {}

    def get_ret(cid):
        if cid not in ret_cache:
            ini = exp_common.build_retrievers(cid, D["d02"], D["pools"], D["meta_by_doc"], index="initial")
            sup = exp_common.build_retrievers(cid, D["d02"], D["pools"], D["meta_by_doc"], index="supplement")
            ret_cache[cid] = (ini, sup)
        return ret_cache[cid]

    def run_pipeline(pair, method, question):
        ini, sup = get_ret(pair["company_id"])
        is_rel = pair["kind"] in ("direction", "pending") or bool(
            (gold_by_q.get(pair["base_qid"]) or {}).get("relation_tail"))
        return pipeline.run_question(
            question, ini, by_id, supplement_pool=sup["fused"], method=method,
            temperature=0.1, graph_edges=graph_by_cid.get(pair["company_id"], []),
            relation_hint=is_rel)

    done = set()
    if os.path.exists(args.out):
        for r in common.read_jsonl(args.out):
            done.add((r.get("pair_id"), r.get("arm")))
    f = io.open(args.out, "a", encoding="utf-8")

    def emit(rec):
        key = (rec.get("pair_id"), rec.get("arm"))
        if key in done:
            return
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        done.add(key)

    def rec_base(pair, arm, row, eacc, why, source):
        emit({
            "pair_id": "BASE:%s" % pair["base_qid"], "scope": "base", "class": "原题", "kind": "original",
            "base_qid": pair["base_qid"], "company_id": pair["company_id"], "company": pair["company"],
            "arm": arm, "question": pair["base_question"],
            "answer": row.get("answer", ""), "insufficient": bool(row.get("insufficient")),
            "parse_fail": bool(row.get("parse_fail")), "n_findings": row.get("n_findings", len(row.get("findings") or [])),
            "n_rejected": row.get("n_rejected", len(row.get("rejected") or [])),
            "calls": row.get("calls", (row.get("trace") or {}).get("calls", 0)),
            "stop_reason": row.get("stop_reason", (row.get("trace") or {}).get("stop_reason", "")),
            "latency_s": row.get("latency_s", (row.get("trace") or {}).get("latency_s", 0)),
            "judge_correct": int(eacc), "judge_reason": why, "source": source,
            "rule_triggered": "", "rule_changed": False, "rule_notes": "",
            "answer_before_rule": "",
        })

    # original-question base: M1/M4 reuse e2e4; relation questions are re-run on M4 with D05
    if not args.skip_base:
        seen = set()
        for p in pairs:
            qid = p["base_qid"]
            if qid in seen:
                continue
            seen.add(qid)
            q = q_by_id[qid]
            g = gold_by_q.get(qid) or {}
            r1 = e2e4.get((qid, "M1"))
            if r1:
                rec_base(p, "M1", r1, r1.get("eacc", 0), r1.get("judge_reason", ""), "e2e4")
            else:
                r = run_pipeline(p, "M1", q["question"])
                e, why = run_m1m4.judge(g, q["question"], r)
                rec_base(p, "M1", {**r, "n_findings": len(r.get("findings") or []),
                                   "n_rejected": len(r.get("rejected") or [])}, e, why, "x2-rerun")
            if g.get("relation_tail"):
                r = run_pipeline(p, "M4", q["question"])
                e, why = run_m1m4.judge(g, q["question"], r)
                rec_base(p, "M4", {**r, "n_findings": len(r.get("findings") or []),
                                   "n_rejected": len(r.get("rejected") or [])}, e, why, "x2-graph")
                rec_base(p, "M4+rule", {**r, "n_findings": len(r.get("findings") or []),
                                        "n_rejected": len(r.get("rejected") or [])}, e, why, "x2-graph·rule-noop")
            else:
                r4 = e2e4.get((qid, "M4"))
                if r4:
                    rec_base(p, "M4", r4, r4.get("eacc", 0), r4.get("judge_reason", ""), "e2e4")
                    rec_base(p, "M4+rule", r4, r4.get("eacc", 0), r4.get("judge_reason", ""), "e2e4·rule-noop")
                else:
                    r = run_pipeline(p, "M4", q["question"])
                    e, why = run_m1m4.judge(g, q["question"], r)
                    rec_base(p, "M4", {**r, "n_findings": len(r.get("findings") or []),
                                       "n_rejected": len(r.get("rejected") or [])}, e, why, "x2-rerun")
                    rec_base(p, "M4+rule", {**r, "n_findings": len(r.get("findings") or []),
                                            "n_rejected": len(r.get("rejected") or [])}, e, why, "x2-rerun·rule-noop")

    for i, p in enumerate(pairs, 1):
        if all((p["pair_id"], a) in done for a in ("M1", "M4", "M4+rule")):
            continue  # resume: pairs with all three arms already on disk are skipped
        common.log("[pair %d/%d] %s %s" % (i, len(pairs), p["pair_id"], p["class"]))
        # M1 on perturbed questions
        r1 = run_pipeline(p, "M1", p["perturbed_question"])
        e1, why1 = judge_perturbed(p, r1.get("answer", ""))
        emit({
            "pair_id": p["pair_id"], "scope": "perturbed", "class": p["class"], "kind": p["kind"],
            "base_qid": p["base_qid"], "company_id": p["company_id"], "company": p["company"],
            "arm": "M1", "question": p["perturbed_question"], "answer": r1.get("answer", ""),
            "insufficient": bool(r1.get("insufficient")), "parse_fail": bool(r1.get("parse_fail")),
            "n_findings": len(r1.get("findings") or []), "n_rejected": len(r1.get("rejected") or []),
            "calls": (r1.get("trace") or {}).get("calls", 0), "stop_reason": (r1.get("trace") or {}).get("stop_reason", ""),
            "latency_s": (r1.get("trace") or {}).get("latency_s", 0),
            "judge_correct": e1, "judge_reason": why1, "source": "x2",
            "rule_triggered": "", "rule_changed": False, "rule_notes": "", "answer_before_rule": "",
        })
        # M4 on perturbed questions
        r4 = run_pipeline(p, "M4", p["perturbed_question"])
        e4, why4 = judge_perturbed(p, r4.get("answer", ""))
        emit({
            "pair_id": p["pair_id"], "scope": "perturbed", "class": p["class"], "kind": p["kind"],
            "base_qid": p["base_qid"], "company_id": p["company_id"], "company": p["company"],
            "arm": "M4", "question": p["perturbed_question"], "answer": r4.get("answer", ""),
            "insufficient": bool(r4.get("insufficient")), "parse_fail": bool(r4.get("parse_fail")),
            "n_findings": len(r4.get("findings") or []), "n_rejected": len(r4.get("rejected") or []),
            "calls": (r4.get("trace") or {}).get("calls", 0), "stop_reason": (r4.get("trace") or {}).get("stop_reason", ""),
            "latency_s": (r4.get("trace") or {}).get("latency_s", 0),
            "judge_correct": e4, "judge_reason": why4, "source": "x2",
            "rule_triggered": "", "rule_changed": False, "rule_notes": "", "answer_before_rule": "",
        })
        # M4+rules: post-process the same M4 output
        rr = x2_rules.apply_rules(r4.get("answer", ""), p)
        er, whyr = judge_perturbed(p, rr["answer"])
        emit({
            "pair_id": p["pair_id"], "scope": "perturbed", "class": p["class"], "kind": p["kind"],
            "base_qid": p["base_qid"], "company_id": p["company_id"], "company": p["company"],
            "arm": "M4+rule", "question": p["perturbed_question"], "answer": rr["answer"],
            "insufficient": bool(r4.get("insufficient")), "parse_fail": bool(r4.get("parse_fail")),
            "n_findings": len(r4.get("findings") or []), "n_rejected": len(r4.get("rejected") or []),
            "calls": (r4.get("trace") or {}).get("calls", 0), "stop_reason": (r4.get("trace") or {}).get("stop_reason", ""),
            "latency_s": (r4.get("trace") or {}).get("latency_s", 0),
            "judge_correct": er, "judge_reason": whyr, "source": "x2",
            "rule_triggered": "|".join(rr["triggered"]), "rule_changed": bool(rr["changed"]),
            "rule_notes": "；".join(rr["notes"]), "answer_before_rule": r4.get("answer", ""),
        })

    f.close()
    meta = {"model": MODEL, "judge": JUDGE, "pairs": len(pairs), "out": args.out,
            "graph_snapshot": D05, "n_graph_edges": len(D["d05"]),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, io.open(os.path.join(RESULTS, "X2_运行元数据.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    common.log("done: %s" % args.out)


if __name__ == "__main__":
    main()
