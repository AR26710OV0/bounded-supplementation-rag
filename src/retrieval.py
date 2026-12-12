# -*- coding: utf-8 -*-
"""检索组件：分词、BM25（R1）、向量召回（R2）、关键词规则（R3）、RRF 融合（R4）。

对应论文式(1)：R(d,q) = I(d∈L)/(60+rank_L) + I(d∈V)/(60+rank_V)。
"""
import math
import os
import re
import sys

import jieba

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

_stop = set("""的 了 和 是 在 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 自
这 那 与 及 等 对 为 以 于 从 被 把 让 向 或 而 但 若 则 其 该 此 些 什么 哪 是否 多少 如何 截至 目前
公告 年度 报告 公司 企业 请 根据 以下 如下 摘要 情况 相关 进行 披露 显示 表示 以及 关于""".split())


def tokenize(text):
    toks = []
    for t in jieba.lcut(text):
        t = t.strip()
        if not t or t in _stop or re.fullmatch(r"[\d\W]+", t) and not re.fullmatch(r"[0-9.]+%?", t):
            continue
        toks.append(t.lower())
    return toks


def ptext(p):
    """片段的检索侧文本（v2：opencc 繁→简归一；原文见 text 字段）。"""
    return p.get("index_text") or p["text"]


class BM25Retriever:
    """R1 标准 BM25（rank_bm25 实现，jieba 分词）。"""

    def __init__(self, passages):
        from rank_bm25 import BM25Okapi
        self.passages = passages
        self.ids = [p["passage_id"] for p in passages]
        self.corpus = [tokenize(ptext(p)) for p in passages]
        self.bm25 = BM25Okapi(self.corpus)

    def rank(self, query, topk=50):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:topk]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


class KeywordRuleRetriever:
    """R3 现有关键词规则：主题词命中计数 + 问题词加成 + 标题命中 + 来源类型先验。"""

    SOURCE_PRIOR = {"公告": 1.0, "年报": 0.9, "研报": 0.75, "新闻": 0.6, "产品资料": 0.55}

    def __init__(self, passages, meta_by_doc=None):
        self.passages = passages
        self.meta_by_doc = meta_by_doc or {}

    def rank(self, query, topk=50):
        qtoks = tokenize(query)
        res = []
        for p in self.passages:
            text = ptext(p)
            title = self.meta_by_doc.get(p["doc_id"], {}).get("title", "")
            stype = self.meta_by_doc.get(p["doc_id"], {}).get("source_type", "新闻")
            hits = sum(1 for t in set(qtoks) if t in text.lower())
            qboost = sum(1.5 for t in set(qtoks) if t in tokenize(title)) if title else 0
            score = hits + qboost + self.SOURCE_PRIOR.get(stype, 0.5) * min(hits, 3) * 0.3
            if hits > 0:
                res.append((p["passage_id"], float(score)))
        res.sort(key=lambda x: -x[1])
        return res[:topk]


class VectorRetriever:
    """R2 向量召回：BAAI/bge-base-zh-v1.5（本地 CPU）。

    片段向量按企业单文件缓存（cache/emb/<cid>.npz），供不同索引子集复用；
    查询向量进程内缓存。bge 查询侧带指令前缀（检索任务）。
    """

    _inst = None
    _query_cache = {}

    def __init__(self, passages, company_id="__global__"):
        self.passages = passages
        self.ids = [p["passage_id"] for p in passages]
        self.company_id = company_id
        self._build()

    def _model(self):
        if VectorRetriever._inst is None:
            os.environ.setdefault("OMP_NUM_THREADS", "4")
            os.environ.setdefault("MKL_NUM_THREADS", "4")
            import torch
            torch.set_num_threads(min(4, os.cpu_count() or 4))
            from sentence_transformers import SentenceTransformer
            local = os.environ.get("BGE_MODEL_DIR") or os.path.join(
                common.EXP, "models", "bge-base-zh-v1.5")
            src = local if os.path.isdir(local) else "BAAI/bge-base-zh-v1.5"
            VectorRetriever._inst = SentenceTransformer(
                src, cache_folder=os.path.join(common.EXP, "models"))
        return VectorRetriever._inst

    def _encode_passages(self, texts):
        import numpy as np
        model = self._model()
        outs = []
        B = 32
        for i in range(0, len(texts), B):
            outs.append(np.asarray(model.encode(
                texts[i:i + B], normalize_embeddings=True, show_progress_bar=False),
                dtype="float32"))
            if len(texts) > 64 and (i // B) % 8 == 0:
                common.log(f"[emb] {self.company_id} {min(i + B, len(texts))}/{len(texts)}")
        return np.concatenate(outs) if outs else np.zeros((0, 1), dtype="float32")

    def _build(self):
        import numpy as np
        cpath = os.path.join(common.CACHE, "emb", self.company_id + ".npz")
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        store = {}
        if os.path.exists(cpath):
            z = np.load(cpath, allow_pickle=True)
            store = {str(k): z[k] for k in z.files}
        hashes, missing_idx, missing_texts = {}, [], []
        for i, p in enumerate(self.passages):
            h = common.sha256_text(ptext(p)[:1500])
            hashes[i] = h
            if not (str(p["passage_id"]) in store and store.get("__hash__" + str(p["passage_id"])) == h):
                missing_idx.append(i)
                missing_texts.append(ptext(p)[:1500])
        if missing_texts:
            new = self._encode_passages(missing_texts)
            for j, i in enumerate(missing_idx):
                pid = str(self.passages[i]["passage_id"])
                store[pid] = new[j]
                store["__hash__" + pid] = hashes[i]
            np.savez_compressed(cpath, **store)
        self.pemb = np.stack([store[str(p["passage_id"])] for p in self.passages])

    def _encode_query(self, query):
        import numpy as np
        if query in VectorRetriever._query_cache:
            return VectorRetriever._query_cache[query]
        model = self._model()
        # bge 检索任务查询指令前缀
        try:
            emb = model.encode(["为这个句子生成表示以用于检索相关文章：" + query],
                               prompt_name="query", normalize_embeddings=True,
                               show_progress_bar=False)[0]
        except Exception:
            emb = model.encode(["为这个句子生成表示以用于检索相关文章：" + query],
                               normalize_embeddings=True, show_progress_bar=False)[0]
        emb = np.asarray(emb, dtype="float32")
        VectorRetriever._query_cache[query] = emb
        return emb

    def rank(self, query, topk=50):
        import numpy as np
        qemb = self._encode_query(query)
        sims = self.pemb @ qemb
        order = np.argsort(-sims)[:topk]
        return [(self.ids[i], float(sims[i])) for i in order]


def rrf_fuse(list_l, list_v, k=60, topk=50):
    """式(1)：两路排名以倒数排名融合。返回 (passage_id, rrf_score, rank)。"""
    score = {}
    for r, (pid, _) in enumerate(list_l, start=1):
        score[pid] = score.get(pid, 0.0) + 1.0 / (k + r)
    for r, (pid, _) in enumerate(list_v, start=1):
        score[pid] = score.get(pid, 0.0) + 1.0 / (k + r)
    out = sorted(score.items(), key=lambda x: -x[1])[:topk]
    return [(pid, s, i + 1) for i, (pid, s) in enumerate(out)]


class FusedRetriever:
    """R4 本文融合配置（v3）：BM25、关键词规则、向量三路加权 RRF。

    与 v2 的差别：关键词一路由“规则排序”换成 BM25（规则排序保留为第二路，权重较低）；
    各路只取前 TOP_EACH 名参与融合（v2 取前 50 名，把长尾片段提到前面，反而拉低了
    前 5 召回）；同文档片段上限由 3 放宽到 5。权重在开发集上选定后冻结。
    """

    W_BM, W_KW, W_V = 1.0, 0.0, 0.3
    TOP_EACH = 10

    def __init__(self, kw_ret, bm25_ret, vec_ret, passages, meta_by_doc=None, topk_each=None,
                 doc_cap=3):
        self.kw, self.bm, self.vec = kw_ret, bm25_ret, vec_ret
        self.passages = passages
        self.by_id = {p["passage_id"]: p for p in passages}
        self.meta_by_doc = meta_by_doc or {}
        self.topk_each = topk_each or self.TOP_EACH
        self.doc_cap = doc_cap

    def rank(self, query, topk=50):
        lists = [(self.W_BM, self.bm.rank(query, self.topk_each)),
                 (self.W_KW, self.kw.rank(query, self.topk_each)),
                 (self.W_V, self.vec.rank(query, self.topk_each))]
        score = {}
        for w, lst in lists:
            if w <= 0:
                continue
            for r, (pid, _s) in enumerate(lst, start=1):
                score[pid] = score.get(pid, 0.0) + w / (60 + r)
        fused = [(pid, s, i + 1) for i, (pid, s) in
                 enumerate(sorted(score.items(), key=lambda x: -x[1])[:topk * 3])]
        out, seen_doc = [], {}
        for pid, s, r in fused:
            doc = self.by_id[pid]["doc_id"]
            seen_doc[doc] = seen_doc.get(doc, 0) + 1
            # 同一文档最多保留 doc_cap 个片段，防止单文件刷屏（消融可关闭）
            if self.doc_cap and seen_doc[doc] > self.doc_cap:
                continue
            out.append((pid, s, r))
            if len(out) >= topk:
                break
        # BM25 首项保留：若首位不在融合结果中，置于末尾保底
        bm = lists[0][1]
        if bm:
            first_bm = bm[0][0]
            if first_bm not in {pid for pid, _, _ in out}:
                out.append((first_bm, 0.0, len(out) + 1))
        return out
