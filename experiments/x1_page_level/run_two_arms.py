# -*- coding: utf-8 -*-
"""X1 two-arm run: pooled retrieval (A) versus pooled retrieval plus bge-reranker-base page-level reranking (B).

Example:
  python x1_run.py --dataset 272 --split dev --depth 20
  python x1_run.py --dataset 272 --split dev --depth 50
  python x1_run.py --dataset 272 --split test --depth 50
  python x1_run.py --dataset 144 --split test --depth 50
  python x1_run.py --dataset 125 --split test --depth 50
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import time

import jieba
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import config  # noqa: E402
DATA = os.path.join(ROOT, "data", "x1")
CACHE = os.path.join(config.CACHE, "x1")
RESULTS = os.path.join(ROOT, "results", "x1")
EMB_MODEL = config.EMB_MODEL
RERANK_MODEL = config.RERANK_MODEL
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
RRF_K = 60
W_BM = 1.0
W_VEC = 0.3
TOP_EACH = 100

STOP = set("""的 了 和 是 在 我 有 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 自
这 那 与 及 等 对 为 以 于 从 被 把 让 向 或 而 但 若 则 其 该 此 些 什么 哪 是否 多少 如何 截至 目前
公告 年度 报告 公司 企业 请 根据 以下 如下 摘要 情况 相关 进行 披露 显示 表示 以及 关于""".split())


def tokenize(text):
    out = []
    for t in jieba.lcut_for_search(text or ""):
        t = t.strip().lower()
        if not t or t in STOP:
            continue
        if re.fullmatch(r"[\W_]+", t):
            continue
        if len(t) == 1 and not re.match(r"[0-9a-z]", t):
            continue
        out.append(t)
    return out


def load_jsonl(path):
    with io.open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def safe_company(c):
    return hashlib.md5(c.encode("utf-8")).hexdigest()[:10]


def page_chunks(text):
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return [""]
    if len(t) <= 650:
        return [t]
    # Preregistered setting: 600-character window, 500-character stride; long pages yield at most 3 blocks
# (head / middle / tail) to bound CPU cost
    chunks = [t[i:i + 600] for i in range(0, len(t), 500)]
    if len(chunks) > 3:
        idx = sorted({0, round((len(chunks) - 1) / 2), len(chunks) - 1})
        chunks = [chunks[i] for i in idx]
    return chunks


class DenseStore:
    def __init__(self, dataset, company):
        path = os.path.join(CACHE, "emb_%s_%s.npz" % (dataset, safe_company(company)))
        if not os.path.exists(path):
            raise FileNotFoundError("missing embedding cache: %s (run x1_embed.py --dataset %s)" % (path, dataset))
        z = np.load(path, allow_pickle=True)
        self.ids = list(z["ids"])
        self.emb = z["emb"].astype("float32")
        self.index = {pid: i for i, pid in enumerate(self.ids)}

    def scores(self, qvec):
        return self.emb @ qvec


class Reranker:
    def __init__(self):
        torch.set_num_threads(min(24, os.cpu_count() or 8))
        self.tok = AutoTokenizer.from_pretrained(RERANK_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL).eval()

    @torch.inference_mode()
    def score_pages(self, query, texts, batch_size=64):
        pairs = []
        owner = []
        for pi, text in enumerate(texts):
            for ch in page_chunks(text):
                pairs.append((query, ch))
                owner.append(pi)
        best = [-1e9] * len(texts)
        if not pairs:
            return best
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            enc = self.tok(
                [x[0] for x in batch],
                [x[1] for x in batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            logits = self.model(**enc).logits.view(-1).float().cpu().numpy()
            for j, s in enumerate(logits):
                pi = owner[start + j]
                if s > best[pi]:
                    best[pi] = float(s)
        return best


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)


def bootstrap_ci(rows, n_boot=10000, seed=20261208):
    diffs = np.array([r["b_hit5"] - r["a_hit5"] for r in rows if r["gold_n"] > 0], dtype=float)
    if len(diffs) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        sample = rng.choice(diffs, size=len(diffs), replace=True)
        vals.append(sample.mean())
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize(rows, dataset, split, depth):
    ans = [r for r in rows if r["gold_n"] > 0]
    out = {
        "dataset": dataset,
        "split": split,
        "depth": depth,
        "n_all": len(rows),
        "n_answerable": len(ans),
        "n_insufficient": len(rows) - len(ans),
        "arms": {},
        "pool_full_hit": round(100.0 * sum(r["pool_hit"] for r in ans) / max(1, len(ans)), 1),
    }
    for arm in ("a", "b"):
        out["arms"][arm] = {
            "full_hit5": round(100.0 * sum(r[arm + "_hit5"] for r in ans) / max(1, len(ans)), 1),
            "full_hit1": round(100.0 * sum(r[arm + "_hit1"] for r in ans) / max(1, len(ans)), 1),
            "page_recall5": round(100.0 * sum(r[arm + "_recall5"] for r in ans) / max(1, len(ans)), 1),
            "mrr5": round(sum(r[arm + "_mrr5"] for r in ans) / max(1, len(ans)), 4),
        }
    b = sum(1 for r in ans if r["a_hit5"] == 0 and r["b_hit5"] == 1)
    c = sum(1 for r in ans if r["a_hit5"] == 1 and r["b_hit5"] == 0)
    out["flips"] = {
        "improved_b_only": b,
        "regressed_a_only": c,
        "both_hit": sum(1 for r in ans if r["a_hit5"] == 1 and r["b_hit5"] == 1),
        "both_miss": sum(1 for r in ans if r["a_hit5"] == 0 and r["b_hit5"] == 0),
        "delta_pp": round(out["arms"]["b"]["full_hit5"] - out["arms"]["a"]["full_hit5"], 1),
    }
    out["mcnemar_exact_p"] = round(mcnemar_exact(b, c), 6)
    out["bootstrap_95ci_delta_pp"] = [round(x * 100, 1) if x is not None else None for x in bootstrap_ci(ans)]
    out["by_task_type"] = {}
    for task in sorted({r["task_type"] for r in ans}):
        sub = [r for r in ans if r["task_type"] == task]
        out["by_task_type"][task] = {
            "n": len(sub),
            "a_hit5": round(100.0 * sum(r["a_hit5"] for r in sub) / len(sub), 1),
            "b_hit5": round(100.0 * sum(r["b_hit5"] for r in sub) / len(sub), 1),
            "improved": sum(1 for r in sub if r["a_hit5"] == 0 and r["b_hit5"] == 1),
            "regressed": sum(1 for r in sub if r["a_hit5"] == 1 and r["b_hit5"] == 0),
        }
    out["by_answerability"] = {}
    for ab in sorted({r["answerability"] for r in rows}):
        sub = [r for r in rows if r["answerability"] == ab]
        out["by_answerability"][ab] = {
            "n": len(sub),
            "n_with_gold": sum(1 for r in sub if r["gold_n"] > 0),
            "a_hit5": round(100.0 * sum(r["a_hit5"] for r in sub if r["gold_n"] > 0) / max(1, sum(1 for r in sub if r["gold_n"] > 0)), 1),
            "b_hit5": round(100.0 * sum(r["b_hit5"] for r in sub if r["gold_n"] > 0) / max(1, sum(1 for r in sub if r["gold_n"] > 0)), 1),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["125", "144", "272"])
    ap.add_argument("--split", default="test", choices=["test", "dev", "all"])
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--max-questions", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    pages = load_jsonl(os.path.join(DATA, "pages_%s.jsonl" % args.dataset))
    questions = load_jsonl(os.path.join(DATA, "questions_%s.jsonl" % args.dataset))
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]
    if args.max_questions:
        questions = questions[:args.max_questions]

    by_company = collections.defaultdict(list)
    for p in pages:
        by_company[p["company"]].append(p)
    for c in by_company:
        by_company[c].sort(key=lambda p: p["page_id"])

    print("[load] %s split=%s pages=%d questions=%d depth=%d" % (args.dataset, args.split, len(pages), len(questions), args.depth), flush=True)

    # BM25 index: one per company
    bm25 = {}
    page_by_id = {}
    for company, ps in by_company.items():
        corpus = [tokenize(p["text"]) for p in ps]
        bm25[company] = BM25Okapi(corpus)
        for p in ps:
            page_by_id[p["page_id"]] = p
    print("[bm25] companies=%d" % len(bm25), flush=True)

    # The vector model is used for the query only; page vectors are read from the cache
    torch.set_num_threads(min(16, os.cpu_count() or 8))
    emb_model = SentenceTransformer(EMB_MODEL, device="cpu")
    emb_model.max_seq_length = 384
    dense = {c: DenseStore(args.dataset, c) for c in by_company}
    query_cache = {}
    print("[dense] cached companies=%d" % len(dense), flush=True)

    reranker = Reranker()
    print("[rerank] loaded", RERANK_MODEL, flush=True)

    rows = []
    t0 = time.time()
    for qi, q in enumerate(questions, 1):
        company = q["company"]
        ps = by_company.get(company, [])
        gold = set(q["gold_pages"])
        if not ps:
            rows.append({
                "qid": q["qid"], "company": company, "task_type": q.get("task_type", ""),
                "answerability": q.get("answerability", ""), "split": q.get("split", ""),
                "gold_pages": ";".join(sorted(gold)), "gold_n": len(gold),
                "pool_pages": "", "a_top5": "", "b_top5": "",
                "pool_hit": 0, "a_hit5": 0, "a_hit1": 0, "a_recall5": 0.0, "a_mrr5": 0.0,
                "b_hit5": 0, "b_hit1": 0, "b_recall5": 0.0, "b_mrr5": 0.0, "flip": 0,
            })
            continue

        # Fused pooling
        scores = collections.defaultdict(float)
        bm_scores = bm25[company].get_scores(tokenize(q["question"]))
        bm_order = np.argsort(-bm_scores)[:TOP_EACH]
        for rank, i in enumerate(bm_order, 1):
            if bm_scores[i] <= 0:
                continue
            scores[ps[int(i)]["page_id"]] += W_BM / (RRF_K + rank)

        if q["question"] not in query_cache:
            qv = emb_model.encode([QUERY_PREFIX + q["question"]], normalize_embeddings=True, show_progress_bar=False)[0]
            query_cache[q["question"]] = qv.astype("float32")
        qv = query_cache[q["question"]]
        sims = dense[company].scores(qv)
        d_order = np.argsort(-sims)[:TOP_EACH]
        for rank, i in enumerate(d_order, 1):
            pid = dense[company].ids[int(i)]
            scores[pid] += W_VEC / (RRF_K + rank)

        pool = [pid for pid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:args.depth]]
        pool_pages = [page_by_id[pid] for pid in pool if pid in page_by_id]
        a_top5 = pool[:5]

        # Arm B: cross-encoder page-level reranking
        rs = reranker.score_pages(q["question"], [p["text"] for p in pool_pages], batch_size=64)
        order = sorted(range(len(pool_pages)), key=lambda i: (-rs[i], i))
        b_top5 = [pool_pages[i]["page_id"] for i in order[:5]]
        b_scores = {pool_pages[i]["page_id"]: round(float(rs[i]), 4) for i in range(len(pool_pages))}

        def metrics(top5):
            s = set(top5)
            inter = gold & s
            hit = int(bool(gold) and gold <= s)
            hit1 = int(bool(gold) and gold <= set(top5[:1]))
            recall = len(inter) / len(gold) if gold else 0.0
            mrr = 0.0
            for rank, pid in enumerate(top5, 1):
                if pid in gold:
                    mrr = 1.0 / rank
                    break
            return hit, hit1, recall, mrr

        a_hit, a_hit1, a_rec, a_mrr = metrics(a_top5)
        b_hit, b_hit1, b_rec, b_mrr = metrics(b_top5)
        rows.append({
            "qid": q["qid"], "company": company, "task_type": q.get("task_type", ""),
            "answerability": q.get("answerability", ""), "split": q.get("split", ""),
            "gold_pages": ";".join(sorted(gold)), "gold_n": len(gold),
            "pool_pages": ";".join(pool),
            "a_top5": ";".join(a_top5),
            "b_top5": ";".join(b_top5),
            "pool_hit": int(bool(gold) and gold <= set(pool)),
            "a_hit5": a_hit, "a_hit1": a_hit1, "a_recall5": round(a_rec, 4), "a_mrr5": round(a_mrr, 4),
            "b_hit5": b_hit, "b_hit1": b_hit1, "b_recall5": round(b_rec, 4), "b_mrr5": round(b_mrr, 4),
            "flip": b_hit - a_hit,
            "b_scores": json.dumps(b_scores, ensure_ascii=False),
        })
        if qi % 20 == 0 or qi == len(questions):
            print("[progress] %d/%d %.1fs" % (qi, len(questions), time.time() - t0), flush=True)

    out_csv = args.out or os.path.join(RESULTS, "x1_%s_%s_d%d_per_question.csv" % (args.dataset, args.split, args.depth))
    fields = ["qid", "company", "task_type", "answerability", "split", "gold_pages", "gold_n",
              "pool_pages", "a_top5", "b_top5", "pool_hit",
              "a_hit5", "a_hit1", "a_recall5", "a_mrr5", "b_hit5", "b_hit1", "b_recall5", "b_mrr5", "flip", "b_scores"]
    with io.open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, args.dataset, args.split, args.depth)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    out_json = out_csv.replace("_per_question.csv", "_summary.json")
    if out_json == out_csv:
        out_json = out_csv[:-4] + "_summary.json" if out_csv.endswith(".csv") else out_csv + "_summary.json"
    with io.open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("[wrote]", out_csv, out_json)


if __name__ == "__main__":
    main()
