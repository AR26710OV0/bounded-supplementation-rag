# -*- coding: utf-8 -*-
"""指标体系：Recall@k / nDCG@k / 完整证据组命中率 / EAcc / ErrIns / 线索 P,R,F1 / Wilcoxon。"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

GAIN = {2: 2.0, 1: 1.0, 0: 0.0}  # 充分=2 部分支持=1 无关=0


def relevance(pid, gold_sets):
    """片段相对标准证据组的充分性等级：出现在任一充分组=2，出现在部分支持组=1。"""
    for g in gold_sets.get("sufficient", []):
        if pid in g:
            return 2
    for g in gold_sets.get("partial", []):
        if pid in g:
            return 1
    return 0


def recall_at_k(ranked_ids, gold_sets, k):
    gold = set().union(*gold_sets["sufficient"]) if gold_sets.get("sufficient") else set()
    if not gold:
        return None  # 证据不足题不适用
    top = set(ranked_ids[:k])
    return len(gold & top) / len(gold)


def group_hit(ranked_ids, gold_sets, k):
    """完整有效证据组命中率：至少一组充分证据全部进入前 k。"""
    if not gold_sets.get("sufficient"):
        return None
    top = set(ranked_ids[:k])
    return int(any(set(g) <= top for g in gold_sets["sufficient"]))


def ndcg_at_k(ranked_ids, gold_sets, k):
    if not gold_sets.get("sufficient"):
        return None
    dcg = sum((2 ** GAIN[relevance(pid, gold_sets)] - 1) / math.log2(i + 2)
              for i, pid in enumerate(ranked_ids[:k]))
    ideal = sorted((GAIN[relevance(pid, gold_sets)] for pid in
                   set().union(*gold_sets["sufficient"]) | set().union(*gold_sets.get("partial", [[]])) if
                   GAIN[relevance(pid, gold_sets)] > 0), reverse=True)
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def macro(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def eacc(judged):
    """judged: [{correct: bool, supported: bool, answerable: True}, ...]；拒答计入分母。"""
    ans = [j for j in judged if j["answerable"]]
    if not ans:
        return None
    return sum(1 for j in ans if j["correct"] and j["supported"]) / len(ans)


def err_ins(judged):
    ins = [j for j in judged if not j["answerable"]]
    if not ins:
        return None
    return sum(1 for j in ins if j.get("substantive")) / len(ins)


def wilcoxon(paired_a, paired_b):
    """Wilcoxon 符号秩检验，返回 p 值；样本不足返回 None。"""
    try:
        from scipy.stats import wilcoxon
        diff = [a - b for a, b in zip(paired_a, paired_b) if a is not None and b is not None]
        if len(diff) < 6 or all(d == 0 for d in diff):
            return None
        stat, p = wilcoxon(diff)
        return float(p)
    except Exception:
        return None
