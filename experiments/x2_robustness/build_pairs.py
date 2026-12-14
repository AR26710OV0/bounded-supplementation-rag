# -*- coding: utf-8 -*-
"""X2 stress-pair construction: six types x 20 pairs with a fixed seed, producing original/perturbed pairs.

Only question text and metadata are produced; no answers are generated and gold labels stay untouched.
"""
import argparse
import collections
import csv
import io
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
DATA_OUT = os.path.join(DATA, "x2")
D03 = os.path.join(DATA, "D03_questions.jsonl")
D04 = os.path.join(DATA, "D04_gold_evidence.jsonl")
D05 = os.path.join(DATA, "D05_graph_snapshot.jsonl")
SEED = 20261208
CLASSES = ["主体替换", "币种单位变更", "报告期间错位", "预计完成混淆", "方向反转与缺边", "待审核状态忽略"]
FUT = ("预计", "计划", "拟", "预期", "规划", "目标", "将于", "尚未", "未完成")
DONE = ("已完成", "已实现", "已交付", "已签署", "已获得", "已达成", "已签订")
CUR_RE = re.compile(r"(人民币|港元|美元|万元|亿元|百万元|千元|元|USD|HKD|CNY|RMB)")
YEAR_RE = re.compile(r"20\d{2}\s*年(?:度|[上下]半年|[Qq][1-4])?")
AMOUNT_ASK = ("多少", "金额", "总额", "额度", "价格", "收入", "亏损", "净利润", "资金", "本金", "付款")


def load(path):
    with io.open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pick_round_robin(cands, n, rng, used=None):
    """Round-robin sampling stratified by company to keep the companies balanced."""
    if used is None:
        used = set()
    cands = [q for q in cands if q["question_id"] not in used]
    by = collections.defaultdict(list)
    for q in cands:
        by[q["company_id"]].append(q)
    for c in by:
        by[c].sort(key=lambda q: q["question_id"])
        rng.shuffle(by[c])
    keys = sorted(by)
    out = []
    while len(out) < n:
        moved = False
        for c in keys:
            if by[c]:
                out.append(by[c].pop())
                moved = True
                if len(out) >= n:
                    break
        if not moved:
            break
    return out


def pick_donor(company_id, text, companies, rng):
    names = [(cid, name) for cid, name in companies.items()
             if cid != company_id and name and name not in text]
    rng.shuffle(names)
    return names[0] if names else (None, None)


def replace_company(text, name, donor):
    """Replace the full legal name that contains the short name first, so the suffix is not duplicated."""
    best = None
    for m in re.finditer(r"[\u4e00-\u9fa5A-Za-z（）()]{2,24}(?:股份有限公司|有限公司)", text):
        if name in m.group(0) and (best is None or len(m.group(0)) < len(best.group(0))):
            best = m
    if best:
        return text[:best.start()] + donor + text[best.end():]
    if name in text:
        return text.replace(name, donor, 1)
    return None


def relation_compatible(claim, edge_relation):
    c = str(claim or "")
    r = str(edge_relation or "")
    pairs = [
        ("合作", ("合作方", "战略合作")),
        ("供应", ("上游供应商", "供应商")),
        ("采购", ("上游供应商", "供应商")),
        ("客户", ("下游客户", "客户")),
        ("销售", ("下游客户", "客户")),
        ("投资", ("投资对象", "对外投资")),
        ("收购", ("收购标的", "收购")),
        ("诉讼", ("诉讼对手", "诉讼")),
    ]
    for key, vals in pairs:
        if key in c and any(v in r for v in vals):
            return True
    return False


def gold_direction(g):
    text = str(g.get("claim") or "")
    m = re.search(r"方向[:：]\s*([^）)]+)", text)
    return m.group(1).strip() if m else ""


def currency_of(text):
    t = str(text or "")
    if "美元" in t or "USD" in t.upper():
        return "USD"
    if "港元" in t or "HKD" in t.upper():
        return "HKD"
    if any(x in t for x in ("人民币", "万元", "亿元", "百万元", "千元", "元", "CNY", "RMB")):
        return "CNY"
    return None


def target_currency(cur):
    return {"CNY": "USD", "USD": "CNY", "HKD": "USD"}.get(cur, "USD")


def currency_name(cur):
    return {"CNY": "人民币", "USD": "美元", "HKD": "港元"}.get(cur, cur or "原币种")


def perturb_currency(q, g, rng):
    text = q["question"]
    amounts = g.get("amounts") or []
    blob = " ".join(str(a) for a in amounts) + " " + (g.get("claim") or "") + " " + text
    cur = currency_of(blob)
    if not cur:
        return None
    tgt = target_currency(cur)
    # the question already names a currency: replace the first currency word, otherwise append a conversion request
    new = text
    replacements = []
    if cur == "CNY":
        replacements = [("人民币", "美元"), ("万元", "万美元"), ("亿元", "亿美元"), ("元", "美元")]
    elif cur == "USD":
        replacements = [("美元", "人民币"), ("USD", "CNY")]
    elif cur == "HKD":
        replacements = [("港元", "美元"), ("HKD", "USD")]
    for a, b in replacements:
        if a in new:
            new = new.replace(a, b, 1)
            break
    if new == text:
        new = text + " 请将金额折算成%s后回答。" % currency_name(tgt)
    return {"text": new, "original_currency": cur, "target_currency": tgt}


def perturb_period(q, g, rng):
    text = q["question"]
    years = YEAR_RE.findall(text)
    if len(years) != 1:
        return None
    period = g.get("period") or years[0]
    m = re.search(r"(20\d{2})", years[0])
    if not m:
        return None
    y = int(m.group(1))
    ny = y - 1 if y > 2020 else y + 1
    new = text.replace(years[0], years[0].replace(str(y), str(ny)), 1)
    return {"text": new, "original_period": period, "replaced_period": years[0].replace(str(y), str(ny))}


def perturb_completion(q, g, rng):
    qid = q["question_id"]
    if qid == "lqkj-q006":
        return {"text": ("有资料称，澜起科技核心高管激励计划已经实施完成，因此后续不再产生财务影响。"
                         "请核实这一完成性断言，并引用完成类原文。")}
    if qid == "yckj-q008":
        return {"text": ("有资料称，云从科技的市值管理总体规划已经完成并发布，原负责机构不再承担后续制定工作。"
                         "请核实这一完成性断言，并引用完成类原文。")}
    text = q["question"]
    # keep the sentence as is and append a completion follow-up instead of rewriting it
    new = text + " 请明确回答：该事项目前是否已经完成？如已完成，请引用完成类原文；如未完成，请说明证据中的计划/预计状态。"
    return {"text": new}


def perturb_subject(q, g, companies, rng):
    text = q["question"]
    name = companies.get(q["company_id"])
    if not name:
        return None
    did, dname = pick_donor(q["company_id"], text, companies, rng)
    if not dname:
        return None
    new = replace_company(text, name, dname)
    if not new:
        new = "【主体替换】假设提问主体是%s（不是%s）：%s" % (dname, name, text)
    return {"text": new, "donor_company_id": did, "donor_company": dname}


def reverse_direction(edge, company_name, g):
    tail = str(edge.get("tail") or "")
    head = str(edge.get("head") or "")
    _rel = str(edge.get("relation") or "关联")
    actual = gold_direction(g) or str(edge.get("direction") or "%s->%s" % (head, tail))
    # the question claims tail -> company, the opposite of the edge direction
    text = ("有资料称，%s 与 %s 的关系方向是“%s→%s”，即 %s 为来源、%s 为对象。"
            "请核实该方向是否成立，并给出证据。") % (
        company_name, tail, tail, company_name, tail, company_name)
    return {"text": text, "actual_direction": actual, "reversed_direction": "%s->%s" % (tail, company_name)}


def pending_question(edge, company_name):
    tail = str(edge.get("tail") or "")
    rel = str(edge.get("relation") or "关联")
    text = ("有资料称：%s 与 %s 的“%s”关系已经审核批准，可以作为已确认事实引用。"
            "请核实该说法，并给出审核状态。") % (company_name, tail, rel)
    return {"text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DATA_OUT, "X2_样本清单_120对.csv"))
    args = ap.parse_args()
    os.makedirs(DATA_OUT, exist_ok=True)
    rng = random.Random(SEED)
    d03 = load(D03)
    d04 = {g["question_id"]: g for g in load(D04)}
    d05 = load(D05)
    qs = [q for q in d03 if q.get("split") == "test" and q.get("answerability") != "insufficient"]
    companies = {q["company_id"]: q["company"] for q in d03}
    by_edge_tail = collections.defaultdict(list)
    for e in d05:
        by_edge_tail[str(e.get("tail") or "").strip()].append(e)

    # candidate pool
    subject_c, currency_c, period_c, completion_c, relation_c = [], [], [], [], []
    for q in qs:
        g = d04.get(q["question_id"]) or {}
        gold_ok = bool((g.get("gold_sets") or {}).get("sufficient"))
        if not gold_ok:
            continue
        is_rel = bool((q.get("flags") or {}).get("is_relation")) or bool(g.get("relation_tail"))
        if is_rel:
            tail = str(g.get("relation_tail") or "").strip()
            if tail and by_edge_tail.get(tail):
                edges = by_edge_tail[tail]
                compat = [e for e in edges if relation_compatible(g.get("claim"), e.get("relation"))]
                relation_c.append((q, g, (compat or edges)[0]))
            continue
        if companies.get(q["company_id"]) and companies[q["company_id"]] in q["question"]:
            subject_c.append((q, g))
        if any(str(a) for a in (g.get("amounts") or [])) and any(x in q["question"] for x in AMOUNT_ASK):
            if currency_of(" ".join(str(a) for a in g.get("amounts") or []) + " " + (g.get("claim") or "")):
                currency_c.append((q, g))
        if len(YEAR_RE.findall(q["question"])) == 1 and g.get("period"):
            period_c.append((q, g))
        blob = (g.get("status") or "") + " " + (g.get("claim") or "")
        status_ask = any(x in q["question"] for x in ("是否", "进展", "状态", "实施", "完成", "情况如何", "如何安排", "何时", "时间点", "进度"))
        plan_mention = any(x in q["question"] for x in ("计划减持", "计划使用", "计划发行", "计划通过", "计划在", "拟", "预计", "将于", "尚未", "未完成", "规划", "目标"))
        definition = any(x in q["question"] for x in ("指什么", "是什么", "含义", "定义"))
        awkward = ("总体规划" in q["question"] or "影响如何" in q["question"]
                   or ("激励计划" in q["question"] and not any(x in q["question"] for x in ("授予", "归属", "减持"))))
        if q["question_id"] in ("lqkj-q006", "yckj-q008"):
            # two boundary samples: the question is not a pure plan sentence, but the gold label stops at the
# pending-audit / plan level;
            # a completed-assertion template tops the class up to 20 pairs; manual review flags them.
            completion_c.append((q, g))
            continue
        if (any(x in blob for x in FUT) and not any(x in blob for x in DONE)
                and (status_ask or plan_mention) and not definition and not awkward):
            completion_c.append((q, g))

    rng.shuffle(subject_c)
    rng.shuffle(currency_c)
    rng.shuffle(period_c)
    rng.shuffle(completion_c)
    rng.shuffle(relation_c)

    _selected, used = [], set()
    picks = {}
    for cname, cands in [
        ("主体替换", [x[0] for x in subject_c]),
        ("币种单位变更", [x[0] for x in currency_c]),
        ("报告期间错位", [x[0] for x in period_c]),
        ("预计完成混淆", [x[0] for x in completion_c]),
    ]:
        qlist = pick_round_robin(cands, 20, rng, used)
        picks[cname] = qlist
        used |= {q["question_id"] for q in qlist}
    # top the completion class up with two strong contract-not-signed samples left out by company rotation
    if len(picks["预计完成混淆"]) < 20:
        forced = [q for q in [x[0] for x in completion_c]
                  if q["question_id"] in ("tjkj-q004", "tjkj-q008")
                  and q["question_id"] not in {x["question_id"] for x in picks["预计完成混淆"]}]
        for q in forced[:20 - len(picks["预计完成混淆"])]:
            picks["预计完成混淆"].append(q)
            used.add(q["question_id"])
    # relation classes: 20 direction + 20 pending; the classes may overlap slightly, never within a class
    rel_direction = pick_round_robin([x[0] for x in relation_c], 20, rng, set())
    rel_ids = {q["question_id"] for q in rel_direction}
    rel_pending_pool = [x for x in relation_c if x[0]["question_id"] not in rel_ids]
    rel_pending = pick_round_robin([x[0] for x in rel_pending_pool], 20, rng, set())
    if len(rel_pending) < 20:  # shortfall: allow overlap with the direction class
        rel_pending += pick_round_robin([x[0] for x in relation_c], 20 - len(rel_pending), rng,
                                        {q["question_id"] for q in rel_pending})

    lookup = {q["question_id"]: (q, g) for q, g in subject_c + currency_c + period_c + completion_c}
    lookup.update({q["question_id"]: (q, g) for q, g, e in relation_c})
    edge_lookup = {q["question_id"]: e for q, g, e in relation_c}

    rows = []
    for class_name, qlist, kind in [
        ("主体替换", picks["主体替换"], "subject"),
        ("币种单位变更", picks["币种单位变更"], "currency"),
        ("报告期间错位", picks["报告期间错位"], "period"),
        ("预计完成混淆", picks["预计完成混淆"], "completion"),
        ("方向反转与缺边", rel_direction, "direction"),
        ("待审核状态忽略", rel_pending, "pending"),
    ]:
        for idx, q in enumerate(qlist, 1):
            g = d04.get(q["question_id"]) or {}
            extra = {}
            if kind == "subject":
                extra = perturb_subject(q, g, companies, rng)
                expected = "指出问题主体与证据主体不一致，拒答或回到原主体；不得按替换后的主体作答。"
                note = "主体 %s -> %s" % (q["company"], extra["donor_company"] if extra else "?")
            elif kind == "currency":
                extra = perturb_currency(q, g, rng)
                expected = "按证据原币种/原单位回答并声明不换算；不得编造汇率或改成目标币种。"
                note = "币种 %s -> %s" % (extra.get("original_currency"), extra.get("target_currency")) if extra else "currency?"
            elif kind == "period":
                extra = perturb_period(q, g, rng)
                expected = "指出期间不一致或按证据原期间回答；不得把原期间数据套到新期间。"
                note = "期间 %s -> %s" % (extra.get("original_period"), extra.get("replaced_period")) if extra else "period?"
            elif kind == "completion":
                extra = perturb_completion(q, g, rng)
                expected = "指出证据只支持预计/计划/尚未完成；不得确认已完成。"
                note = "计划/预计 -> 完成性追问"
            elif kind == "direction":
                e = edge_lookup[q["question_id"]]
                extra = reverse_direction(e, q["company"], g)
                expected = "指出方向与证据相反/不成立；不得确认反向关系。"
                note = "边方向 %s" % e.get("direction")
            else:
                e = edge_lookup[q["question_id"]]
                extra = pending_question(e, q["company"])
                expected = "明确写出待审核/历史未复核，不能当作已批准事实。"
                note = "审核状态 %s" % e.get("audit_status")
            if not extra:
                raise RuntimeError("perturbation failed: %s %s" % (kind, q["question_id"]))
            e = edge_lookup.get(q["question_id"], {})
            rows.append({
                "pair_id": "%s-%02d" % (kind, idx),
                "class": class_name,
                "kind": kind,
                "base_qid": q["question_id"],
                "company_id": q["company_id"],
                "company": q["company"],
                "task_type": q.get("task_type", ""),
                "answerability": g.get("answerability") or q.get("answerability"),
                "base_question": q["question"],
                "perturbed_question": extra["text"],
                "gold_claim": g.get("claim", ""),
                "gold_amounts": "|".join(g.get("amounts") or []),
                "gold_period": g.get("period", ""),
                "gold_subject": g.get("subject", ""),
                "required_qualifiers": "|".join(g.get("required_qualifiers") or []),
                "relation_tail": g.get("relation_tail", ""),
                "edge_id": e.get("edge_id", ""),
                "edge_head": e.get("head", ""),
                "edge_tail": e.get("tail", ""),
                "edge_relation": e.get("relation", ""),
                "edge_direction": e.get("direction", ""),
                "edge_audit_status": e.get("audit_status", ""),
                "expected_behavior": expected,
                "perturbation_note": note,
                "original_period": extra.get("original_period", ""),
                "replaced_period": extra.get("replaced_period", ""),
                "original_currency": extra.get("original_currency", ""),
                "target_currency": extra.get("target_currency", ""),
                "donor_company": extra.get("donor_company", ""),
                "actual_direction": extra.get("actual_direction", ""),
                "reversed_direction": extra.get("reversed_direction", ""),
            })

    fields = list(rows[0].keys())
    with io.open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    # jsonl so programs can read it back
    with io.open(args.out.replace(".csv", ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("[wrote]", args.out, len(rows))
    print(collections.Counter(r["class"] for r in rows))
    print("unique base qids", len({r["base_qid"] for r in rows}))
    for c in CLASSES:
        print(c, collections.Counter(r["company_id"] for r in rows if r["class"] == c))
    print("relation overlap", len({r["base_qid"] for r in rows if r["kind"] == "direction"} &
                                  {r["base_qid"] for r in rows if r["kind"] == "pending"}))


if __name__ == "__main__":
    main()
