# -*- coding: utf-8 -*-
"""X1 page-vector cache: encode page vectors per company with bge-base-zh-v1.5.

Usage:
  python x1_embed.py --dataset 125
  python x1_embed.py --dataset 144
  python x1_embed.py --dataset 272
"""
import argparse
import collections
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import config  # noqa: E402
DATA = os.path.join(ROOT, "data", "x1")
CACHE = os.path.join(config.CACHE, "x1")
MODEL = config.EMB_MODEL
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def load_jsonl(path):
    with io.open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def safe_company(c):
    return hashlib.md5(c.encode("utf-8")).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["125", "144", "272"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-seq-length", type=int, default=384)
    args = ap.parse_args()

    os.makedirs(CACHE, exist_ok=True)
    pages = load_jsonl(os.path.join(DATA, "pages_%s.jsonl" % args.dataset))
    by_company = collections.defaultdict(list)
    for p in pages:
        by_company[p["company"]].append(p)

    torch.set_num_threads(min(16, os.cpu_count() or 8))
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = args.max_seq_length

    for company, ps in sorted(by_company.items()):
        path = os.path.join(CACHE, "emb_%s_%s.npz" % (args.dataset, safe_company(company)))
        ids = [p["page_id"] for p in ps]
        hashes = [hashlib.sha1(p["text"].encode("utf-8")).hexdigest() for p in ps]
        if os.path.exists(path):
            z = np.load(path, allow_pickle=True)
            if list(z["ids"]) == ids and list(z["hashes"]) == hashes:
                print("[skip] %s %s %d pages" % (args.dataset, company, len(ps)), flush=True)
                continue
        print("[embed] %s %s %d pages" % (args.dataset, company, len(ps)), flush=True)
        t0 = time.time()
        emb = model.encode(
            [p["text"] for p in ps],
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype("float32")
        np.savez_compressed(path, ids=np.array(ids, dtype=object), hashes=np.array(hashes, dtype=object), emb=emb)
        print("[done] %s %s %s shape=%s %.1fs" % (args.dataset, company, os.path.basename(path), emb.shape, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
