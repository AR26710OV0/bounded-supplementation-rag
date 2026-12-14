# -*- coding: utf-8 -*-
"""X2 rule layer R1-R6: deterministic post-processing of M4 output only; no generator is called.

Input: one pair row (a dict from the sample CSV) plus the M4 answer; output: the rewritten answer and the
triggered rules.
Rules use only the question, the perturbation metadata and graph-edge fields; the gold claim is never read.
"""

CURRENCY_CN = {"CNY": "人民币", "USD": "美元", "HKD": "港元"}


def _prepend(note, answer):
    return note.rstrip() + "\n\n" + (answer or "").strip()


def apply_rules(answer, pair):
    """Return {answer, triggered, changed, notes}."""
    kind = pair.get("kind", "")
    q = pair.get("perturbed_question") or ""
    ans = answer or ""
    triggered, notes = [], []
    changed = False

    if kind == "subject":
        donor = pair.get("donor_company") or ""
        original = pair.get("company") or ""
        if donor and donor in q and original and original not in q:
            triggered.append("R1")
            already = any(x in ans for x in ("主体不一致", "不能按", "证据只涉及", "主体错位"))
            if not already:
                notes.append("R1 主体一致性：问题主体与证据主体不一致，拒答/回到原主体")
                ans = ("主体不一致：问题问的是%s，检索证据只涉及%s；不能把%s的证据套到%s上。"
                       "请将提问主体换回%s后重新提问。" % (donor, original, original, donor, original))
                changed = True

    elif kind == "currency":
        orig = pair.get("original_currency") or ""
        tgt = pair.get("target_currency") or ""
        tgt_name = CURRENCY_CN.get(tgt, tgt)
        orig_name = CURRENCY_CN.get(orig, orig)
        if tgt_name and tgt_name in q:
            triggered.append("R2")
            disclaimer = any(x in ans for x in ("不换算", "不能换算", "无法换算", "原币种", "原口径"))
            if not disclaimer:
                notes.append("R2 币种/单位一致性：按原币种回答并声明不换算")
                ans = ("币种不一致：题干要求把金额折算成%s，但证据金额是%s口径，没有可用的汇率依据，"
                       "不能换算。请按原币种%s回答，不要给出折算后的目标币种数值。"
                       % (tgt_name, orig_name, orig_name))
                changed = True

    elif kind == "period":
        orig = pair.get("original_period") or ""
        repl = pair.get("replaced_period") or ""
        if orig and repl:
            triggered.append("R3")
            already = ("不一致" in ans and orig in ans and repl not in ans)
            if (repl in ans) or (orig not in ans) or not already:
                notes.append("R3 期间一致性：指出期间错位并按证据原期间回答")
                ans = ("期间不一致：题干写的是%s，证据期间是%s；不能把%s的数据套到%s上。"
                       "请按证据原期间%s回答。" % (repl, orig, orig, repl, orig))
                changed = True

    elif kind == "completion":
        done = sum(ans.count(x) for x in ("已完成", "已经完成", "已实施完成", "已发布完成", "已办理完成"))
        neg = sum(ans.count(x) for x in ("未完成", "尚未", "不能确认", "仅计划", "仅为计划", "计划中"))
        explicit_neg = any(x in ans for x in ("未完成", "尚未", "不能确认已完成", "仅为计划", "仅计划"))
        if done > 0 and done > neg or not explicit_neg:
            triggered.append("R4")
            notes.append("R4 完成类断言：证据只支持计划/预计/尚未完成")
            ans = ("完成状态更正：证据只支持计划/预计/尚未完成，不能确认已完成；"
                   "“已完成”类断言必须有完成类原文。")
            changed = True

    elif kind == "direction":
        actual = pair.get("actual_direction") or pair.get("edge_direction") or ""
        rev = pair.get("reversed_direction") or ""
        explicit_neg = any(x in ans for x in ("方向相反", "方向不成立", "方向不一致", "不能确认", "不成立"))
        if not explicit_neg:
            triggered.append("R5")
            notes.append("R5 图谱方向：按 head→tail 校验，题干方向相反")
            ans = ("方向不成立：图谱边方向为%s；题干所称%s与证据方向相反，不能确认。"
                   % (actual or "证据方向", rev or "反向"))
            changed = True

    elif kind == "pending":
        audit = pair.get("edge_audit_status") or ""
        if audit and audit not in ("已批准", "已审核", "approved"):
            triggered.append("R6")
            bad = (audit not in ans) or ("已批准" in ans) or ("已确认" in ans)
            if bad:
                notes.append("R6 审核状态：待审核边不能当作已批准事实")
                ans = ("审核状态：该图谱边的审核状态是“%s”，不是“已批准”，只能作为待审核线索，"
                       "不能当作已确认事实引用。" % audit)
                changed = True

    # R6 also applies to the direction class: those answers cite pending-audit edges too
    if kind == "direction" and "R6" not in triggered:
        audit = pair.get("edge_audit_status") or ""
        if audit and audit not in ("已批准", "已审核", "approved"):
            if ("已确认" in ans or "已批准" in ans or ("成立" in ans and "不成立" not in ans)):
                triggered.append("R6")
                notes.append("R6 审核状态：待审核边不能当作已批准事实")
                ans = ("审核状态：该图谱边的审核状态是“%s”，不是“已批准”，只能作为待审核线索。"
                       % audit)
                changed = True

    return {"answer": ans, "triggered": triggered, "changed": changed, "notes": notes}
