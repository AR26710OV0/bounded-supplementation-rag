"""Repository-wide paths and runtime settings.

Every path is resolved relative to the repository root, so the package can be
cloned and run anywhere. Secrets and model locations are read from environment
variables (see ``.env.example``); no credential or absolute path is hard-coded.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, ".cache")
MODELS = os.environ.get("RAG_MODELS_DIR", os.path.join(ROOT, "models"))
EMB_MODEL = os.environ.get("RAG_EMB_MODEL", os.path.join(MODELS, "bge-base-zh-v1.5"))
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", os.path.join(MODELS, "bge-reranker-base"))

API_KEY = os.environ.get("RAG_API_KEY", "")
API_URL = os.environ.get(
    "RAG_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/chat/completions"
)
GEN_MODEL = os.environ.get("RAG_GEN_MODEL", "glm-4-flash")
JUDGE_MODEL = os.environ.get("RAG_JUDGE_MODEL", "glm-4.5-flash")
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

for _d in (DATA, RESULTS, CACHE):
    os.makedirs(_d, exist_ok=True)
