# `experiments/` — experiment entry points

Each subdirectory is self-contained and resolves every path through
`src/config.py` (repository root). Run from the repository root.

| Directory | Paper role | Needs a model? |
|---|---|---|
| `e1_retrieval_comparison/` | Table 2: BM25 vs vector vs keyword rules vs fusion | yes for R2/R4 (bge); BM25/rule arms are offline |
| `e2_e4_generation/` | M1–M4, B, C, G_OFF, NO_DIV generation and judging | yes |
| `e5_stress/` | Table 5: 45 paraphrase + 30 stress pairs | no (recomputes from frozen records) |
| `x1_page_level/` | page-level two-arm comparison on 125 / 144 / 272 | embeddings only |
| `x2_robustness/` | 120 perturbed pairs, rule layer, aggregation | yes for `run_x2.py` |
| `x3_bm25_single/` | BM25-only four-arm control (M1, M1+, M2, M4) | yes |
| `x11_model_swap/` | re-run of M1+ / M2 / M4 on a second generator | yes |

## Entry points

```bash
# Table 2
python experiments/e1_retrieval_comparison/run_e1.py

# page-level retrieval (272 / 144 / 125)
python experiments/x1_page_level/embed_pages.py --dataset 272
python experiments/x1_page_level/run_two_arms.py --dataset 272 --tag d20
python experiments/x1_page_level/analyze_x1.py --tag d20

# robustness pairs
python experiments/x2_robustness/build_pairs.py
python experiments/x2_robustness/run_x2.py --backend ollama
python experiments/x2_robustness/analyze_x2.py

# stress table (Table 5)
python experiments/e5_stress/analyze_stress.py

# BM25 single-route control
python experiments/x3_bm25_single/run_x3.py
python experiments/x3_bm25_single/analyze_x3.py

# model swap
python experiments/x11_model_swap/run_x11.py --backend ollama
python experiments/x11_model_swap/analyze_x11.py

# generation runner
python experiments/e2_e4_generation/run_generation.py --method M4 --config 1 --backend ollama
```

`run_generation.py` exposes `install_backend(model, backend=...)`; the X-series
runners import it and default to the local `ollama` backend so that no API key is
required to inspect the code paths.

## Deliberate omissions

- **Page-corpus builder.** `build_pages.py` cut the `x1/pages_*.jsonl` files from
  the original PDF corpus. Those PDFs are third-party documents that cannot be
  redistributed, so the builder is not shipped; the frozen page corpora are.
- **Model weights.** `bge-base-zh-v1.5` and the reranker are downloaded on first
  use into `RAG_MODELS_DIR` (default `./models`, git-ignored). They are not part of
  this repository.
- **Private judging sheets.** The human clue-coding sheet behind the Clue P/R/F1
  columns is not redistributable; those cells are reference values.
