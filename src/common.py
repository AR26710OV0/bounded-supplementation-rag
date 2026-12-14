"""Shared utilities: paths, JSONL I/O, hashing and run configurations."""
import hashlib
import json
import os
import random
import time

import config

EXP = config.ROOT
DATA = config.DATA
RESULTS = config.RESULTS
CACHE = config.CACHE

# Three fixed random initialisations used in the paper (named config 1/2/3;
# raw seed numbers are not used as labels).
CONFIGS = {
    "config1": {"label": "config-1", "temperature": 0.1, "seed": 101},
    "config2": {"label": "config-2", "temperature": 0.3, "seed": 202},
    "config3": {"label": "config-3", "temperature": 0.5, "seed": 303},
}


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def api_key():
    """Return the API key from the environment; never from a committed file."""
    key = config.API_KEY or os.environ.get("RAG_API_KEY", "")
    if not key:
        raise RuntimeError(
            "RAG_API_KEY is not set. Copy .env.example to .env and export the key "
            "before running experiments that call a hosted model."
        )
    return key


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + str(msg), flush=True)
