# Reproduction notes

This document records the exact environment, commands and expected outputs used
to verify the release. It is written so that a reviewer can repeat the check on a
clean machine in under ten minutes.

## 1. Environment

| Item | Value used for verification |
|---|---|
| OS | Windows 11 (also runs on Ubuntu 22.04) |
| Python | 3.11 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| jieba | 0.42.1 |
| opencc-python-reimplemented | 0.1.7 |
| rank-bm25 | 0.2.2 |
| matplotlib | 3.10.6 |

`torch`, `transformers` and `sentence-transformers` are only needed to rerun the
generation or embedding stages. Tables 2–6 are reproduced from the frozen records
and do **not** import them.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

## 2. One-command table reproduction

### v15.0 verifier (Tables 2–8 + Tables S12–S13)

```bash
python analysis/reproduce_all_tables_v15.py
```

Recomputes the 454 cells of the v15.0 manuscript from the raw frozen records
(including the two H2 annotation spreadsheets, read with `openpyxl`) and writes
`analysis/verification_v15.md`. It needs only the standard library plus
`openpyxl` (no numpy, no network). Success criterion:

```
VERIFICATION COMPLETE: 454/454 PASSED, 0 FAILED, 0 REFERENCE-ONLY.
```

The check covers Tables 2–8 with 95% Wilson confidence intervals (plus the M4
refusal CI), Table S12 (H2 human calibration, post-stratified estimates and the
false-negative mechanism breakdown) and Table S13 (exact McNemar tests, paired
bootstrap CIs and Holm–Bonferroni-adjusted p-values for the end-to-end, layer
and retrieval families), together with the 60-question cost probe and the
Llama-3.1-8B model-swap replication.

### v14.0 verifier (Tables 2–8 + Tables S12–S13; kept for the record)

```bash
python analysis/reproduce_all_tables_v14.py
```

Recomputes the same 454 cells of the v14.0 manuscript and writes
`analysis/verification_v14.md`. Success criterion:

```
VERIFICATION COMPLETE: 454/454 PASSED, 0 FAILED, 0 REFERENCE-ONLY.
```

### v13.0 verifier (Tables 2–8 + Table S12; kept for the record)

```bash
python analysis/reproduce_all_tables_v13.py
```

Recomputes the 245 cells of the v13.0 manuscript from the raw frozen records
(including the two H2 annotation spreadsheets, read with `openpyxl`) and writes
`analysis/verification_v13.md`. Success criterion:

```
VERIFICATION COMPLETE: 245/245 PASSED, 0 FAILED, 0 REFERENCE-ONLY.
```

### Legacy v1.0.1 check (Tables in v10 numbering)

```bash
python scripts/reproduce_all_tables.py
```

This is the checklist entry point; it wraps `analysis/reproduce_all_tables.py`.
Runtime: about 25 s on a laptop (BM25 over the 272-question page corpus dominates).

Outputs:

| File | Content |
|---|---|
| `results/tables/table2_retrieval.csv` | Recall@5, Recall@10, nDCG@5, full-group hit@5 for R1–R4 |
| `results/tables/table3_main.csv` | EAcc, ErrIns, citation support, clue P/R/F1, provenance |
| `results/tables/table4_budget.csv` | rounds, generation calls, interface calls |
| `results/tables/table5_stress.csv` | six perturbation types × M1/M4 error rates |
| `results/tables/table6_expansion.csv` | 144/125 × all/MH/XD page-level metrics |
| `results/tables/verification.md` | cell-by-cell comparison against `expected/paper_tables_v10.json` |

Success criterion: `verification.md` ends with the line

```
**All recomputable cells match the manuscript within tolerance.**
```

If a cell fails, the script prints the cell name and both values and exits
non-zero.

## 3. Figures

### v15.0 figures

```bash
python analysis/make_figures_v15.py
```

Writes the six English vector figures of the v15.0 manuscript to `figures/`
(`fig_framework_en.pdf`, `fig_pipeline_en.pdf`, `fig_our_results_en.pdf`,
`fig_comparative_en.pdf`, `fig_qualitative_cases_en.pdf`, `fig_ablation_en.pdf`);
the numbers and Wilson CIs are computed from the frozen verified records and the
data figures use a Times/STIX serif family matching the LaTeX body. Uses only
matplotlib and numpy; no LaTeX installation is required.

Note: the copy shipped in `figures/` is the final-submission editorial layout
(six vector figures plus `fig_graphical_abstract_en.pdf` and `.png`);
`make_figures_v15.py` reproduces the same numeric content in the earlier v15.0
layout and will overwrite the six PDFs if run.

### v14.0 figures (kept for the record)

```bash
python analysis/make_figures_v14.py
```

Writes the six English vector figures of the v14.0 manuscript to `figures/`
(same filenames as above).

### v13.0 figures

```bash
python analysis/make_figures_v13.py
```

Writes the six English vector figures of the v13.0 manuscript to `figures/`
(same filenames as above); the numbers are transcribed from the verified tables.
Uses only matplotlib; no LaTeX installation is required.

```bash
python analysis/make_figures.py
```

Legacy two-figure script (v1.0.1): writes `figures/fig_framework_en.pdf|.png`
and `figures/fig_pipeline_en.pdf|.png` at 300 dpi.

## 4. Individual experiment scripts

All scripts resolve paths from the repository root through `src/config.py`; no
script contains an absolute path. Run them from the repository root.

### 4.1 E1 — retrieval comparison (Table 2)

```bash
python experiments/e1_retrieval_comparison/run_e1.py
```

Reads `data/D01_source_manifest.jsonl`, `data/D02_passages.jsonl`,
`data/D04_gold_evidence.jsonl`. Writes per-question retrieval records under
`results/e1/`. The BM25 and rule arms are deterministic and offline. The vector
arm (`R2`) and fusion arm (`R4`) need the embedding stack
(`torch`, `sentence-transformers`) and `bge-base-zh-v1.5`; place the model under
`models/bge-base-zh-v1.5` or allow the first run to download it. The one-command
Table 2 check in §2 reads the frozen `results/e1/per_question.jsonl` and does not
need the model.

### 4.2 X1 — page-level retrieval (three question sets)

```bash
python experiments/x1_page_level/embed_pages.py --dataset 272
python experiments/x1_page_level/run_two_arms.py --dataset 272 --tag d20
python experiments/x1_page_level/analyze_x1.py --tag d20
```

`embed_pages.py` is the only step that downloads an embedding model; skip it and
use the released page vectors if you only need the analysis. `analyze_x1.py`
prints the three-set summary (272 / 144 / 125) and writes
`results/x1/x1_all_datasets_per_question_d20.csv`.

### 4.3 X2 — perturbation robustness (120 pairs)

```bash
python experiments/x2_robustness/build_pairs.py      # already frozen in data/x2/
python experiments/x2_robustness/run_x2.py --backend ollama
python experiments/x2_robustness/analyze_x2.py
```

Verification used the frozen raw records:
`results/x2/per_pair.csv` is regenerated byte-identically from
`results/x2/raw_per_question.jsonl` (SHA-256 checked during packaging).

### 4.4 X3 — BM25-only four-arm control

```bash
python experiments/x3_bm25_single/run_x3.py
python experiments/x3_bm25_single/analyze_x3.py
```

`analyze_x3.py` reproduces `results/x3/per_question.csv` byte-identically from the
raw JSONL (SHA-256 checked).

### 4.5 X11 — model swap

```bash
python experiments/x11_model_swap/run_x11.py --backend ollama
python experiments/x11_model_swap/analyze_x11.py
```

`analyze_x11.py` reproduces `results/x11/per_question.csv` byte-identically
(SHA-256 checked).

### 4.6 E5 — stress perturbations (Table 5)

```bash
python experiments/e5_stress/analyze_stress.py
```

Reads `data/e5/pairs_75.jsonl`, `results/e5/predictions.jsonl` (150) and
`results/e5/annotations.jsonl` (150), plus `data/D10_annotations.jsonl` for the
original-question labels. Recomputes the six-type × M1/M4 stress error rates and
the 45-pair paraphrase flip rates (correct-label change vs. the original question
at config 1), asserts every value equals the frozen `results/e5/summary.json`,
and writes `results/e5/table5_recomputed.csv`,
`results/e5/table5_paraphrase_recomputed.csv` and
`results/e5/summary_recomputed.json`.

`analysis/reproduce_all_tables.py` imports `compute_paraphrase` from this
script, so the one-command check reports the same 5/45 and 6/45 from the
released labels instead of copying `summary.json`.

### 4.7 E2–E4 generation runner

```bash
python experiments/e2_e4_generation/run_generation.py \
    --method M4 --config 1 --backend ollama \
    --questions data/D03_questions.jsonl \
    --out results/e2/per_question_e2e4.jsonl
```

Backends:

- `ollama` — local server at `OLLAMA_BASE_URL` (default
  `http://127.0.0.1:11434`), model set by `RAG_GEN_MODEL`.
- `zhipu` — hosted endpoint, requires `RAG_API_KEY` and `RAG_BASE_URL`.

This path is provided for transparency. The manuscript's numbers come from the
frozen `data/D09_predictions.jsonl`, not from a fresh run: model nondeterminism,
provider drift and sampling settings make exact regeneration impossible.

## 5. How the judging fields were produced

`data/D10_annotations.jsonl` contains one record per
`(question_id, method, config)` with:

- `correct` — the answer matches the gold claim (entity, period, direction,
  amount within tolerance);
- `supported` — every reported finding is backed by a retrieved passage that
  contains the claimed number/qualifier; `False` when at least one finding is
  unsupported, `None` when the question was refused or no finding was produced;
- `substantive` — the answer asserts a claim rather than refusing.

`EAcc = mean(correct == True and supported is not False)` over the 227 answerable
questions. `ErrIns = mean(substantive == True)` over the 45 insufficient-evidence
questions. When several records exist for the same key (re-runs), the last record
of `config == 1` is used, matching the manuscript's frozen pipeline.

## 6. Common issues

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: opencc` | install `opencc-python-reimplemented`, not `opencc` |
| `ModuleNotFoundError: rank_bm25` | install `rank-bm25` |
| Figures show missing glyphs | install a CJK font; the shipped figures are English-only |
| `FileNotFoundError: data/D09_predictions.jsonl` | run from the repository root, not from `analysis/` |
| Table 6 values differ from an older copy of the manuscript | the v10.0 script reused the top-10 page set for the @5 column; v10.1 recomputes full-group@5 with k = 5 from `results/ext/expansion_eval_v3_per_question.csv` |
