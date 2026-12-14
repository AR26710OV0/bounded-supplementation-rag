# -*- coding: utf-8 -*-
"""Metrics: Recall@k, nDCG@k, full-evidence-group hit rate, EAcc, ErrIns, clue precision/recall/F1 and Wilcoxon."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GAIN = {2: 2.0, 1: 1.0, 0: 0.0}  # sufficient = 2, partial support = 1, irrelevant = 0


def relevance(pid, gold_sets):
    """Sufficiency grade of a passage against the gold evidence groups: 2 when it appears in any
    sufficient group, 1 when it appears in a partially supportive group."""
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
        return None  # not applicable to insufficient-evidence questions
    top = set(ranked_ids[:k])
    return len(gold & top) / len(gold)


def group_hit(ranked_ids, gold_sets, k):
    """Full evidence-group hit rate: at least one sufficient group ranks entirely within the top k."""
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
    """judged: [{correct: bool, supported: bool, answerable: True}, ...]; abstentions stay in the denominator."""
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
    """Wilcoxon signed-rank test returning the p value, or None when there are too few samples."""
    try:
        from scipy.stats import wilcoxon
        diff = [a - b for a, b in zip(paired_a, paired_b) if a is not None and b is not None]
        if len(diff) < 6 or all(d == 0 for d in diff):
            return None
        stat, p = wilcoxon(diff)
        return float(p)
    except Exception:
        return None
