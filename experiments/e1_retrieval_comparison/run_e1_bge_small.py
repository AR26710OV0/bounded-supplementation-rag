# -*- coding: utf-8 -*-
"""Run deterministic E1 retrieval baseline R2a: BAAI/bge-small-zh-v1.5 (Xiao et al., SIGIR 2024)
on the exact same frozen 227 answerable test questions and D02 passages as run_e1.py.
Outputs results/e1/e1_v12_bge_small.json (summary + per-question top-10 IDs).

The sentence-transformers / torch stack is only needed for this rerun; the shipped
JSON in results/e1/ is the frozen record used by the table verifier.
"""
import json
import os
import sys
import time
import numpy as np
import torch

torch.set_num_threads(min(4, os.cpu_count() or 4))
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import common
import exp_common
import metrics
import retrieval

MODEL_DIR = os.environ.get("RAG_BGE_SMALL_DIR", os.path.join(common.MODELS, "bge-small-zh-v1.5"))
OUT_PATH = os.path.join(common.RESULTS, "e1", "e1_v12_bge_small.json")
TOPK = 10


def main():
    t0 = time.time()
    data = exp_common.load_all()
    # Same frozen evaluation subset as the other tables: the 272 questions with a
    # D09 prediction record (227 answerable + 45 insufficient).
    eval_qids = {r["question_id"] for r in common.read_jsonl(os.path.join(common.DATA, "D09_predictions.jsonl"))}
    test_qs = [q for q in data['d03'] if q['split'] == 'test' and q['question_id'] in eval_qids]
    companies = sorted({q['company_id'] for q in test_qs})
    print(f'[E1-v12] Loading {MODEL_DIR} ...', flush=True)
    model = SentenceTransformer(MODEL_DIR)

    # Encode passages per company (full index = D0 U D+, identical to E1)
    by_cid = {cid: [p for p in data['d02'] if p['company_id'] == cid] for cid in companies}
    embs = {}
    for cid in companies:
        ps = by_cid[cid]
        texts = [retrieval.ptext(p)[:1500] for p in ps]
        t1 = time.time()
        vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        embs[cid] = np.asarray(vecs, dtype='float32')
        print(f'  [{cid}] encoded {len(ps)} passages in {time.time()-t1:.1f}s', flush=True)

    # Encode queries with BGE retrieval instruction prefix (identical to retrieval.py)
    q_texts = ['为这个句子生成表示以用于检索相关文章：' + q['question'] for q in test_qs]
    q_vecs = np.asarray(model.encode(q_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False), dtype='float32')

    r5, r10, ndcg5, grp = [], [], [], []
    ins_top1 = []
    per_q = []
    for q, qv in zip(test_qs, q_vecs):
        cid = q['company_id']
        ps = by_cid[cid]
        sims = embs[cid] @ qv
        order = np.argsort(-sims)[:TOPK]
        ids = [ps[i]['passage_id'] for i in order]
        top_sim = float(sims[order[0]]) if len(order) else 0.0
        per_q.append({'question_id': q['question_id'], 'company_id': cid,
                      'answerability': q['answerability'], 'R2_bge_small': ids, 'top1_sim': round(top_sim, 4)})
        if q['answerability'] == 'insufficient':
            ins_top1.append(top_sim)
            continue
        gs = data['gold_by_q'][q['question_id']]['gold_sets']
        r5.append(metrics.recall_at_k(ids, gs, 5))
        r10.append(metrics.recall_at_k(ids, gs, 10))
        ndcg5.append(metrics.ndcg_at_k(ids, gs, 5))
        grp.append(metrics.group_hit(ids, gs, 5))

    summary = {
        'method': 'R2a BGE-small-zh-v1.5 (SIGIR 2024)',
        'model': 'BAAI/bge-small-zh-v1.5',
        'n_answerable': len(r5),
        'Recall@5': round(metrics.macro(r5), 4),
        'Recall@10': round(metrics.macro(r10), 4),
        'nDCG@5': round(metrics.macro(ndcg5), 4),
        'group_hit@5': round(metrics.macro(grp), 4),
        'insufficient_n': len(ins_top1),
        'insufficient_top1_mean': round(sum(ins_top1) / len(ins_top1), 4),
        'insufficient_top1_lt_030': round(sum(1 for s in ins_top1 if s < 0.30) / len(ins_top1), 4),
        'elapsed_s': round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'per_question': per_q}, f, ensure_ascii=False, indent=2)
    print('[E1-v12] DONE:', json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
