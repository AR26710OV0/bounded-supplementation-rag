# -*- coding: utf-8 -*-
"""End-to-end pipeline: M1 single-pass RAG, M2 fixed follow-up, M3 corrective control, M4 the full method;
ablation variants A-D;
E4 ideal-evidence diagnostic; E6 supplementation budgets (b0/b1/b2). Everything is driven by the METHOD_POLICY
table, frozen as D07.

Policy fields:
- supplement: none | fixed1 | gap2 | gap1 | gap0   (fixed1 = one round regardless of gaps; gapN = gap-driven,
  at most N rounds)
- citation_check: bool (finding-level citation verification; turning it off only disables the pending check,
  not the basic legality check)
- crag: bool (retrieval-quality assessment plus correction, M3 only)
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm

from opencc import OpenCC

CTX_CHAR_BUDGET = 6000
CTX_CHAR_BUDGET_GRAPH = 6800   # relax the budget when graph edges are injected so they do not crowd out ordinary passages
CTX_MAX_PASSAGES = 8
_CC = OpenCC("t2s")


def _s2t(s):
    """Traditional-to-simplified normalisation so verification and retrieval see the same text (v3 fix)."""
    return _CC.convert("" if s is None else str(s))

METHOD_POLICY = {
    # gap_verbatim: before supplementing, run a verbatim-quote check; no quotable sentence means a gap (v3)
    "M1": {"supplement": "none", "citation_check": False, "crag": False, "graph_boost": False, "gap_verbatim": False},
    "M2": {"supplement": "fixed1", "citation_check": False, "crag": False, "graph_boost": False, "gap_verbatim": False},
    "M3": {"supplement": "none", "citation_check": False, "crag": True, "graph_boost": False, "gap_verbatim": False},
    "M4": {"supplement": "gap2", "citation_check": True, "crag": False, "graph_boost": True, "gap_verbatim": True},
    "A": {"supplement": "none", "citation_check": False, "crag": False, "graph_boost": False, "gap_verbatim": False},
    "B": {"supplement": "gap2", "citation_check": False, "crag": False, "graph_boost": True, "gap_verbatim": True},
    "C": {"supplement": "none", "citation_check": True, "crag": False, "graph_boost": False, "gap_verbatim": False},
    "D": {"supplement": "gap2", "citation_check": True, "crag": False, "graph_boost": True, "gap_verbatim": True},
    "M4_b0": {"supplement": "gap0", "citation_check": True, "crag": False, "graph_boost": True, "gap_verbatim": False},
    "M4_b1": {"supplement": "gap1", "citation_check": True, "crag": False, "graph_boost": True, "gap_verbatim": True},
    "M4_b2": {"supplement": "gap2", "citation_check": True, "crag": False, "graph_boost": True, "gap_verbatim": True},
    "IDEAL": {"supplement": "none", "citation_check": True, "crag": False, "graph_boost": False, "gap_verbatim": False},
    # v2 auxiliary ablations: graph removal (otherwise identical to M4); diversity removal is a retriever flag (NO_DIV)
    "G_OFF": {"supplement": "gap2", "citation_check": True, "crag": False, "graph_boost": False, "gap_verbatim": True},
    "NO_DIV": {"supplement": "gap2", "citation_check": True, "crag": False, "graph_boost": True, "gap_verbatim": True},
}

SYS_PROMPT = (
    "你是企业风险研判助手，只依据给定证据片段回答。规则："
    "1) 每个事实性陈述后紧跟依据片段编号如[2]；"
    "2) 证据不足以回答时明确回答“证据不足”并说明缺少什么，不得推测；"
    "3) 严格保留原文限定表述（预计/计划/拟/未经审计/截至）、金额单位与报告期间；"
    "4) 只输出 JSON：{\"answer\": str, \"findings\": [{\"text\": str, \"evidence\": [int]}], "
    "\"insufficient\": bool, \"missing\": str}。"
    "5) 问题所指的主体、币种、期间与证据不一致时，指出不一致并按证据的原主体、原币种、原期间回答，"
    "不得替换主体、不得自行换算币种；"
    "6) 涉及图谱关系的回答须说明该关系的审核状态（待审核/历史未复核/已批准），未说明即属不完整。")


def build_context(passages, by_id, max_passages=CTX_MAX_PASSAGES, budget=CTX_CHAR_BUDGET):
    parts, total = [], 0
    for i, (pid, _s, _r) in enumerate(passages[:max_passages], start=1):
        p = by_id[pid]
        seg = (f"[E{i}] (来源：{p.get('source_type', '')}《{p.get('doc_title', '')}》"
               f"{p.get('pub_date', '')} 第{p.get('page', '?')}页) {p['text']}")
        if total + len(seg) > budget:
            break
        parts.append(seg)
        total += len(seg)
    return "\n\n".join(parts), {i: pid for i, (pid, _s, _r) in
                                enumerate(passages[:max_passages], start=1) if i <= len(parts)}


def ask_model(question, context, temperature=0.1):
    msgs = [{"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": f"证据片段：\n{context}\n\n问题：{question}"}]
    raw = llm.chat(llm.gen_model(), msgs, max_tokens=3000, temperature=temperature,
                   meta={"stage": "answer"})
    try:
        out = llm.extract_json(raw)
    except Exception:
        out = {"answer": raw.strip()[:500], "findings": [], "insufficient": True,
               "missing": "", "parse_fail": True}
    if not isinstance(out, dict):  # the model occasionally returns an array or a bare string
        out = {"answer": raw.strip()[:500], "findings": [], "insufficient": True,
               "missing": "", "parse_fail": True}
    return out


# ---------------- finding-level citation verification (citation binding and finding filtering) ----------------

_NUM = re.compile(r"\d+(?:\.\d+)?")
_NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(百萬|百万|亿|萬|万|千)?")
_UNIT_SCALE = {"亿": 1e8, "萬": 1e4, "万": 1e4, "百萬": 1e6, "百万": 1e6, "千": 1e3}
_QUAL_FUTURE = ("预计", "计划", "拟", "预期", "规划", "目标", "将于")
_QUAL_DONE = ("已完成", "已实现", "已交付", "已签署", "已经", "已获得", "已达成")
_CN_DIGITS = "零一二三四五六七八九"


def _cn_forms(s):
    """Chinese numerals of an Arabic number (common in dates and months), used to match traditional-script text."""
    forms = set()
    if not s.isdigit():
        return forms
    v = int(s)
    if v < 10:
        forms.add(_CN_DIGITS[v])
    elif v < 20:
        forms.add("十" + (_CN_DIGITS[v - 10] if v > 10 else ""))
    elif v < 100:
        t, u = divmod(v, 10)
        forms.add(_CN_DIGITS[t] + "十" + (_CN_DIGITS[u] if u else ""))
    if len(s) == 4:
        forms.add("".join(_CN_DIGITS[int(d)] for d in s))
        forms.add("".join("〇" if d == "0" else _CN_DIGITS[int(d)] for d in s))
    return forms


def _nums(text):
    """Extract numbers and expand the magnitude (13.148wan -> 13.148 and 131480)."""
    vals = []
    for m in _NUM_UNIT.finditer(_s2t(text or "").replace(",", "").replace("，", "")):
        v = float(m.group(1))
        vals.append(v)
        sc = _UNIT_SCALE.get(m.group(2) or "", 1.0)
        if sc != 1.0:
            vals.append(v * sc)
    return vals


def _num_hit(n, vals):
    """Is the number grounded? 2% tolerance; wan/yi/million/thousand conversions count as equal."""
    try:
        nv = float(n)
    except (TypeError, ValueError):
        return False
    for v in vals:
        if v == 0 or nv == 0:
            if v == nv:
                return True
            continue
        if abs(v - nv) / max(abs(v), abs(nv)) < 0.02:
            return True
        for sc in (1e4, 1e8, 1e6, 1e3):
            if abs(v * sc - nv) / max(abs(v * sc), abs(nv)) < 0.02:
                return True
            if abs(v / sc - nv) / max(abs(v / sc), abs(nv)) < 0.02:
                return True
    return False


def validate_finding(finding, idx2pid, by_id, question=""):
    """Return (ok, reason). Checks: valid indices, grounded numbers, consistent qualifiers, content coverage.

    v3 (record-set fix): both the finding and the cited text are converted to simplified first; numbers may come
from the question, the cited passage or its
    adjacent pages in the same document, with wan/yi/million/thousand conversions; coverage counts them too.
    """
    evs = finding.get("evidence") or []
    text = finding.get("text") or ""
    if not evs:
        return False, "无引用编号"
    cited_pids, meta = [], []
    for e in evs:
        try:
            pid = idx2pid.get(int(e))
        except (TypeError, ValueError):
            return False, f"引用编号非法:{e}"
        if pid is None:
            return False, f"引用编号越界:{e}"
        cited_pids.append(pid)
        p = by_id[pid]
        meta.append("%s %s 第%s页" % (p.get("doc_title", ""), p.get("pub_date", ""), p.get("page", "")))
    cited_text = "".join(_s2t(by_id[p].get("index_text") or by_id[p]["text"]) for p in cited_pids)
    adj = []
    for p in cited_pids:
        d, pg = by_id[p]["doc_id"], by_id[p].get("page") or 0
        for qid, q in by_id.items():
            if q["doc_id"] == d and qid not in cited_pids and abs((q.get("page") or 0) - pg) <= 1:
                adj.append(_s2t(q.get("index_text") or q["text"]))
    hay = cited_text + "".join(adj)
    pool = _nums(hay) + _nums(question) + _nums(" ".join(meta))
    norm_text = _s2t(text)
    for m in _NUM.finditer(norm_text):
        n = m.group(0)
        nxt = norm_text[m.end():m.end() + 1]
        if nxt in (".", "、", ")", "）") and float(n) <= 30:
            continue  # a list index, not a factual number
        if n in ("0", "1", "2", "3"):
            continue
        if not _num_hit(n, pool):
            if not any(f in hay for f in _cn_forms(n)):
                return False, f"数字无出处:{n}"
    if any(q in norm_text for q in _QUAL_DONE) and not any(q in hay for q in _QUAL_DONE):
        if any(q in hay for q in _QUAL_FUTURE):
            return False, "完成类断言与预计类证据不符"
    if any(q in norm_text for q in _QUAL_FUTURE) and not any(q in hay for q in _QUAL_FUTURE + _QUAL_DONE):
        return False, "预计类断言无对应限定证据"
    # v3.1: content coverage no longer rejects a finding. Coverage is a lexical heuristic and rejects paraphrased
    # but correct findings, often exactly the ones citing gold passages; rejecting them degrades the answer twice.
    # Verification keeps only factual checks: valid indices, grounded numbers, consistent qualifiers.
    return True, ""


def _check_findings(out, idx2pid, by_id, question):
    kept, rejected = [], []
    for f in out.get("findings") or []:
        ok, reason = validate_finding(f, idx2pid, by_id, question)
        (kept if ok else rejected).append(f if ok else {**f, "reject_reason": reason})
    return kept, rejected


def _cited_pids(out, idx2pid):
    got = set()
    for f in (out.get("findings") or []) + (out.get("rejected") or []):
        for e in f.get("evidence") or []:
            try:
                got.add(idx2pid.get(int(e)))
            except (TypeError, ValueError):
                pass
    return got


def _verbatim_supported(out, idx2pid, by_id):
    """Lightweight sufficiency check: the model must quote a supporting sentence verbatim from the cited text;
no quote means a gap."""
    findings = out.get("findings") or []
    if not findings:
        return False
    text = " ".join(str(f.get("text", "")) for f in findings)
    cited = ""
    for f in findings:
        for e in f.get("evidence") or []:
            try:
                pid = idx2pid.get(int(e))
            except (TypeError, ValueError):
                continue
            if pid:
                p = by_id[pid]
                cited += _s2t(p.get("index_text") or p["text"])
    if not cited:
        return False
    try:
        raw = llm.chat(llm.gen_model(), [
            {"role": "system", "content": "判断陈述是否被给定原文直接支持。必须从原文中逐字摘出一句"
                                          "能支持该陈述的原文；摘不出就判不支持。只输出 JSON："
                                          "{\"quote\": str, \"supported\": bool}"},
            {"role": "user", "content": "原文：" + cited[:2500] + "\n\n陈述：" + text[:600]
                                        + "\n\n是否被原文直接支持？"}],
            max_tokens=300, temperature=0.0, meta={"stage": "verbatim"})
        j = llm.extract_json(raw)
    except Exception:
        return True  # do not punish a failed check itself; leave it to citation verification
    if isinstance(j, list):
        j = j[0] if j and isinstance(j[0], dict) else {}
    if not isinstance(j, dict):
        return True
    cite = _s2t(cited).replace(" ", "")
    quote = _s2t(str(j.get("quote") or "")).replace(" ", "")
    if len(quote) < 6:
        return False
    if quote in cite:
        return True  # verbatim quote found
    qb = {quote[i:i + 2] for i in range(len(quote) - 1)}
    cb = {cite[i:i + 2] for i in range(len(cite) - 1)}
    overlap = len(qb & cb) / len(qb) if qb else 0.0
    if overlap >= 0.85:
        return True  # differs only in punctuation or a single character
    return bool(j.get("supported")) and overlap >= 0.6


def run_question(question, retrievers, by_id, supplement_pool=None, method="M4",
                 temperature=0.1, crag_threshold=0.42, ideal_passages=None,
                 graph_edges=None, relation_hint=False):
    """Run one question. retrievers: {fused, vec}; supplement_pool: fused retriever over the D+ pool;
    graph_edges: graph edges of the company (tail/relation/evidence_pid/audit_status).

    v3: graph edges are injected on demand (they do not crowd out ordinary passages), supplementation is also
triggered by a full verification rejection or a failed quote check,
    stop when no new passage is used, and CRAG handles three retrieval-quality tiers.
    """
    pol = METHOD_POLICY[method]
    t0 = time.time()
    trace = {"method": method, "rounds": [], "calls": 0, "stop_reason": "", "policy": pol}
    extra_slots, budget_chars = 0, CTX_CHAR_BUDGET

    if ideal_passages is not None:  # E4: sufficient source text supplied directly
        ranked = [(pid, 1.0, i + 1) for i, pid in enumerate(ideal_passages)]
    else:
        ranked = retrievers["fused"].rank(question, topk=CTX_MAX_PASSAGES + 4)
        # inject graph edges on demand: only when the counterparty full name is hit and ordinary retrieval does not
# cover the edge text
        if pol["graph_boost"] and relation_hint and graph_edges:
            qn = _s2t(question)
            have_docs = {by_id[p]["doc_id"] for p, _s, _r in ranked[:5]}
            injected = []
            for e in graph_edges:
                tail = _s2t(str(e.get("tail") or ""))
                pid = e.get("evidence_pid")
                if len(tail) < 2 or tail not in qn or not pid or pid not in by_id:
                    continue
                if e.get("source_doc") in have_docs:
                    continue
                if pid in {p for p, _s, _r in ranked} or pid in {p for p, _s, _r in injected}:
                    continue
                injected.append((pid, 2.0, 0))
                if len(injected) >= 2:
                    break
            if injected:
                ranked = injected + ranked
                extra_slots = len(injected)
                budget_chars = CTX_CHAR_BUDGET_GRAPH
                trace["graph_injected"] = [p for p, _s, _r in injected]

    if pol["crag"]:  # M3: three retrieval-quality tiers (keep / augment / replace)
        vec_rank = retrievers["vec"].rank(question, topk=5)
        quality = sum(s for _p, s in vec_rank) / max(1, len(vec_rank))
        trace["retrieval_quality"] = round(quality, 4)
        low, high = crag_threshold, crag_threshold + 0.12
        supp_q = question + " 公司 公告 进展"
        if quality < low:
            ranked = retrievers["fused"].rank(supp_q, topk=CTX_MAX_PASSAGES + 4)
            trace["crag_action"] = "replace"
        elif quality < high:
            ranked2 = retrievers["fused"].rank(supp_q, topk=CTX_MAX_PASSAGES + 4)
            merged = {}
            for pid, s, r in ranked + ranked2:
                merged.setdefault(pid, [pid, s, r])
            ranked = [tuple(v) for v in sorted(merged.values(), key=lambda x: -x[1])]
            trace["crag_action"] = "augment"
        else:
            trace["crag_action"] = "keep"

    def gen(rk, tag):
        ctx, idx2pid = build_context(rk, by_id, CTX_MAX_PASSAGES + extra_slots, budget_chars)
        out = ask_model(question, ctx, temperature)
        trace["calls"] += 1
        trace["rounds"].append({"tag": tag, "ctx_n": len(idx2pid)})
        return out, idx2pid

    def cheap_gap(o, m):
        if o.get("insufficient") or not (o.get("findings") or []):
            return True
        if pol["citation_check"]:
            kept, _ = _check_findings(o, m, by_id, question)
            return not kept
        return False

    out, idx2pid = gen(ranked, "initial")
    init_out, init_idx = out, idx2pid
    resolved = not cheap_gap(out, idx2pid)
    if resolved and pol["gap_verbatim"]:
        resolved = _verbatim_supported(out, idx2pid, by_id)

    supp = pol["supplement"]
    if supp not in ("none", "gap0") and supplement_pool is not None:
        budget = {"fixed1": 1, "gap1": 1, "gap2": 2}[supp]
        have = {pid for pid, _s, _r in ranked}
        for rnd in range(budget):
            if supp.startswith("gap") and resolved:
                trace["stop_reason"] = "缺口已解决"
                break
            supp_rank = supplement_pool.rank(question, topk=CTX_MAX_PASSAGES)
            new = [(pid, s, 999) for pid, s, _r in supp_rank if pid not in have][:3]
            if not new:
                trace["stop_reason"] = "无有效新增"
                break
            ranked = new + ranked
            have |= {pid for pid, _s, _r in new}
            out, idx2pid = gen(ranked, f"supp{rnd + 1}")
            resolved = not cheap_gap(out, idx2pid)
            # no passage added this round was used, so another round cannot help
            if not (_cited_pids(out, idx2pid) & {pid for pid, _s, _r in new}):
                trace["stop_reason"] = "新增未被引用"
                break
        if not trace["stop_reason"]:
            trace["stop_reason"] = "达到轮次预算"
    else:
        trace["stop_reason"] = "未启用补证"

    findings = out.get("findings") or []
    kept, rejected = findings, []
    if pol["citation_check"]:
        kept, rejected = _check_findings(out, idx2pid, by_id, question)
        if findings and not kept and not out.get("insufficient"):
            init_kept, _ = _check_findings(init_out, init_idx, by_id, question)
            if init_kept and init_out is not out:
                # the supplemented answer failed verification entirely: fall back to the initial answer rather than lose a
        # valid conclusion
                out, idx2pid = init_out, init_idx
                kept, rejected = init_kept, []
                trace["fallback"] = "initial"
            else:
                out = {**out, "answer": "证据不足（候选发现未通过引用校验）", "insufficient": True,
                       "downgraded": True}
    trace["latency_s"] = round(time.time() - t0, 2)
    return {
        "question": question, "method": method, "answer": out.get("answer", ""),
        "findings": kept, "rejected": rejected, "insufficient": bool(out.get("insufficient")),
        "missing": out.get("missing", ""), "downgraded": bool(out.get("downgraded")),
        "parse_fail": bool(out.get("parse_fail")), "trace": trace,
        "idx2pid": {str(k): v for k, v in idx2pid.items()},
    }
