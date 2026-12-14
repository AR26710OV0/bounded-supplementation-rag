# -*- coding: utf-8 -*-
"""Answer judging (D10): rule-based annotator A + independent reviewer model (annotator B),
with a third-pass tie-break on disagreements.

Interface used by the released experiments::

    judge(pred, gold, question="", by_id=None) -> dict

returning ``correct`` (answer matches the gold claim), ``supported`` (cited passages hit
acceptable evidence), ``substantive`` (a substantive answer was given where evidence was
insufficient) and the intermediate decisions of each annotator.

Rules for ``rule_correct``: amounts after unit normalisation (quantitative questions only),
reporting period, short subjects, and canonical qualifiers. ``llm_correct`` asks the reviewer
model for semantic equivalence; ``adjudicate`` keeps the rule verdict when both annotators
agree and asks the reviewer model for a strict point-by-point comparison otherwise.

Adapted from the handoff package (github_handoff/judge.py) to the repository interfaces
(``llm.chat`` / ``llm.judge_model`` / ``llm.extract_json``). Prompt text is kept in Chinese
because the corpus and the answers are Chinese; comments and log strings are English.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm  # noqa: E402

try:  # optional dependency, listed in requirements.txt
    from opencc import OpenCC

    _CC = OpenCC("t2s")
except Exception:  # pragma: no cover - fall back to identity if opencc is unavailable
    _CC = None

_NUM = re.compile(r"\d+(?:\.\d+)?")
_UNIT_SCALE = {"亿": 1e8, "萬": 1e4, "万": 1e4, "百萬": 1e6, "百万": 1e6, "千": 1e3,
               "%": 1.0, "角": 0.1}


def _s2t(s):
    """Traditional -> simplified normalisation (opencc); identity if unavailable."""
    if _CC is None:
        return "" if s is None else str(s)
    return _CC.convert("" if s is None else str(s))


def _norm(s):
    return _s2t(re.sub(r"[\s,，、;；()（）【】\[\]]+", "", s or "")).lower()


def _scaled_numbers(text):
    text = _norm(text)
    out = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(百萬|百万|亿|萬|万|千)?", text):
        v = float(m.group(1))
        v *= _UNIT_SCALE.get(m.group(2) or "", 1.0)
        out.append(v)
        out.append(float(m.group(1)))
    return out


def _amount_match(a, answer_nums):
    for av in _scaled_numbers(a):
        if av == 0:
            continue
        for tv in answer_nums:
            if tv != 0 and abs(av - tv) / max(abs(av), abs(tv)) < 0.02:
                return True
    return False


CANON_QUAL = {"预计": ("预计", "预期", "计划", "拟", "预计将", "计划将"),
              "计划": ("计划", "拟", "预计", "规划"),
              "未经审计": ("未经审计", "未审计", "预期", "预计", "初步", "未经审核"),
              "自愿": ("自愿", "自愿性"),
              "合计": ("合计", "共计"), "截至": ("截至", "止", "至")}


def _qual_ok(q, ans_text, question=""):
    hay = _s2t(ans_text + "\n" + (question or ""))
    for canon, aliases in CANON_QUAL.items():
        if q == canon or q in aliases:
            return any(_s2t(a) in hay for a in aliases)
    return _norm(q) in _norm(hay)


def rule_correct(pred, gold, question=""):
    """Annotator A (deterministic): amounts with unit conversion (quantitative items only),
    reporting period, short subject, and canonical qualifiers."""
    if gold.get("answerability") == "insufficient":
        return None
    findings_text = " ".join(str(f.get("text", "")) for f in pred.get("findings", []))
    ans_raw = (pred.get("answer") or "") + findings_text
    if pred.get("insufficient"):
        return False, ["拒答"]
    ans_text = question + "\n" + ans_raw  # the subject may be named in the question only
    missing = []
    subj = _s2t(gold.get("subject") or "")
    if subj and 2 <= len(subj) <= 8 and not subj.startswith(("该", "本")):
        if not any(_s2t(subj[i:i + 2]) in _s2t(ans_text) for i in range(len(subj) - 1)):
            missing.append("subject")
    period = gold.get("period") or ""
    if period and _norm(period) not in _norm(ans_raw):
        yrs = re.findall(r"(20\d{2})", period)
        if yrs and not all(y in ans_raw for y in yrs):
            missing.append("period:%s" % period)
    quantitative = bool(re.search(r"(多少|%|金额|数量|几)", question or ""))
    if quantitative:
        answer_nums = _scaled_numbers(pred.get("answer", "") + findings_text)
        for a in gold.get("amounts") or []:
            if not _amount_match(str(a), answer_nums):
                missing.append("amount:%s" % a)
    for q in gold.get("required_qualifiers") or []:
        if not _qual_ok(str(q), ans_raw, question):
            missing.append("qual:%s" % q)
    return len(missing) == 0, missing


def llm_correct(pred, gold):
    """Annotator B (reviewer model): semantic equivalence counts as correct."""
    claim = gold.get("claim") or gold.get("question", "")
    facts = {k: gold.get(k) for k in ("subject", "period", "amounts", "direction",
                                      "required_qualifiers", "status") if gold.get(k)}
    msgs = [{"role": "system", "content": "你是评测裁判。判定模型回答与标准答案是否一致。"
             "数字允许单位换算等价（如350百万=3.5亿）；限定词语义等价即可（如“报告期内”与具体期间表述、"
             "“未经审计”与“预期/预计”）；否定式等价（“不会提供”与“并未提供/无任何安排提供”）；"
             "表述等价即判 true；拒答（证据不足）对可回答题判 false。只输出 JSON：{\"correct\": bool, \"reason\": str}。"},
            {"role": "user", "content": _json_msg(claim, facts, pred)}]
    raw = llm.chat(llm.judge_model(), msgs, max_tokens=4096, temperature=0.1,
                   meta={"stage": "judge"})
    try:
        return bool(llm.extract_json(raw).get("correct", False))
    except Exception:
        return False


def _json_msg(claim, facts, pred):
    return ("标准答案：" + json.dumps({"claim": claim, **facts}, ensure_ascii=False) +
            "\n\n模型回答：" + json.dumps(
                {"answer": (pred.get("answer") or "")[:800],
                 "findings": [f.get("text", "")[:200] for f in (pred.get("findings") or [])][:6],
                 "insufficient": bool(pred.get("insufficient"))},
                ensure_ascii=False) +
            "\n\n模型回答与标准答案是否一致（correct true/false）？")


def llm_tiebreak(pred, gold):
    """Third annotator (tie-break): strict point-by-point comparison."""
    claim = gold.get("claim") or ""
    facts = {k: gold.get(k) for k in ("subject", "period", "amounts", "direction",
                                      "required_qualifiers") if gold.get(k)}
    answer = (pred.get("answer") or "") + " " + " ".join(
        str(f.get("text", "")) for f in (pred.get("findings") or []))
    msgs = [{"role": "system", "content": "你是终审裁判。逐点核对模型回答是否覆盖标准答案的关键要素"
             "（主体/期间/数字（允许单位换算）/方向/限定词语义等价）。只输出 JSON：{\"correct\": bool}。"},
            {"role": "user", "content": "标准答案：" + json.dumps({"claim": claim, **facts}, ensure_ascii=False)
             + "\n\n模型回答：" + (answer or "")[:900]
             + "\n\n模型回答是否覆盖标准答案关键要素？"}]
    raw = llm.chat(llm.judge_model(), msgs, max_tokens=2048, temperature=0.1,
                   meta={"stage": "tiebreak"})
    try:
        return bool(llm.extract_json(raw).get("correct", False))
    except Exception:
        return None


def adjudicate(rule_result, llm_result, tiebreak=None):
    """Two annotators agree -> final; disagreement -> tie-break; tie-break failure -> keep the
    rule verdict and flag the item."""
    if rule_result is None:
        return None, False
    if bool(rule_result) == bool(llm_result):
        return bool(rule_result), False
    if tiebreak is None:
        return bool(rule_result), True
    return bool(tiebreak), True


def supported(pred, gold_sets, by_id=None, gold=None):
    """Citation support: a gold passage, an adjacent-page passage of the same document, or a
    same-source paraphrase that carries all gold amounts."""
    suff = gold_sets.get("sufficient") or []
    if not suff:
        return None
    gold_pids = set().union(*suff)
    idx2pid = {int(k): v for k, v in (pred.get("idx2pid") or {}).items()}
    gold_meta = {}
    if by_id:
        for gp in gold_pids:
            p = by_id.get(gp)
            if p:
                gold_meta[gp] = (p["doc_id"], p.get("page", 0))
    gold_amounts = [str(a) for a in ((gold or {}).get("amounts") or [])]
    for f in pred.get("findings") or []:
        for e in f.get("evidence") or []:
            try:
                pid = idx2pid.get(int(e))
            except (TypeError, ValueError):
                continue
            if pid in gold_pids:
                return True
            if by_id and pid in by_id:
                pm = by_id[pid]
                for gp, (gd, gpg) in gold_meta.items():
                    if pm["doc_id"] == gd and abs((pm.get("page") or 0) - gpg) <= 1:
                        return True
                # amount anchoring: the cited passage carries every gold amount -> same-source paraphrase
                if gold_amounts:
                    cited = _s2t(pm.get("index_text") or pm["text"]).replace(",", "").replace("，", "")
                    nums = [re.findall(r"[\d.]+", a) for a in gold_amounts]
                    flat = [n for grp in nums for n in grp]
                    if flat and all(n in cited for n in flat):
                        return True
    return False


def substantive(pred):
    if pred.get("insufficient"):
        return False
    return bool(pred.get("findings"))


def judge(pred, gold, question="", by_id=None):
    rc = rule_correct(pred, gold, question)
    if rc is None:
        return {"correct": None, "supported": None, "substantive": substantive(pred),
                "rule_missing": [], "disagree": False}
    ok_rule, missing = rc
    ok_llm = llm_correct(pred, gold)
    tb = None
    if bool(ok_rule) != bool(ok_llm):
        tb = llm_tiebreak(pred, gold)
        if tb is None:
            tb = llm_tiebreak(pred, gold)  # retry the tie-break once before falling back
    final, disagree = adjudicate(ok_rule, ok_llm, tb)
    return {"correct": final, "supported": supported(pred, gold.get("gold_sets", {}),
                                                     by_id, gold),
            "substantive": None, "rule_missing": missing, "disagree": disagree,
            "rule": bool(ok_rule), "llm": bool(ok_llm), "tiebreak": tb}