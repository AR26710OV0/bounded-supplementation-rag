# Bounded-Supplementation RAG — code and data release

Reference implementation and frozen evaluation data for the manuscript
*Multi-Source Evidence Retrieval with Citation Constraints for Risk Analysis of
Science and Technology Innovation Enterprises* (submitted to *Journal of
Information Science*).

The repository is **anonymised for double-blind review**. It reproduces every
reported number in Tables 2–8 and Supplement Tables S12–S13 of the manuscript
(454 recomputed cells, 0 reference-only values) and ships its six vector figures
and graphical abstract in `figures/`, without network access and without any
API key. The one-command table check is offline; only the optional model-backed
reruns need the embedding or generation stack.

---

## 1. What the pipeline does

For each question about a listed science and technology (S&T) innovation
enterprise, the pipeline

1. plans the question along seven dimensions and retrieves candidate pages from
   multi-source public disclosures (announcements, annual reports, research
   notes, media items);
2. fuses lexical (BM25) and dense ranks by reciprocal rank fusion under
   source-diversity, text-validity, traditional–simplified normalisation and
   context-budget constraints (8 passages per round);
3. runs a **sufficiency check** that registers explicit evidence gaps;
4. performs **bounded supplementation**: at most two additional retrieval
   rounds, each driven by the recorded gaps;
5. binds each candidate finding to a verbatim citation and applies
   **programmatic citation constraints** (identifier check, numeric provenance,
   qualifier preservation); unqualified candidates are downgraded or re-cited
   instead of silently kept.

The controlled comparison separates corpus accessibility (whole-pool control),
online supplementation (bounded vs fixed) and citation governance.

## 2. Repository layout

```
.
├── src/                     core library (retrieval, fusion, pipeline, judge, cost log)
├── data/                    frozen dataset release (see docs/DATA_DICTIONARY.md)
│   ├── D01 … D07, D09 … D11  corpus manifest, passages, questions, gold evidence,
│   │                         graph snapshot, supplement and run manifests,
│   │                         predictions, annotations, cost log
│   ├── v7_work/             M1+ per-question predictions and annotations (config 1)
│   ├── x1/                  page-level corpora and questions (125 / 144 / 272)
│   ├── x2/                  120 perturbed pairs for the robustness run
│   ├── e5/                  75 pairs: 45 paraphrases + 30 stress perturbations
│   └── LICENSE_DATA_CC_BY_4.0.txt
├── experiments/
│   ├── e1_retrieval_comparison/    retrieval comparison: BM25 / vector / rules / fusion
│   │                               (run_e1.py; run_e1_bge_small.py = bge-small-zh-v1.5 arm)
│   ├── e2_e4_generation/           generation runner (M1–M4, B, C, G_OFF, NO_DIV)
│   ├── e5_stress/                  45 paraphrase + 30 stress evaluation
│   ├── x1_page_level/              page-level retrieval over three question sets
│   ├── x2_robustness/              perturbation pairs, rule layer, aggregation
│   ├── x3_bm25_single/             BM25-only four-arm control
│   └── x11_model_swap/             model-swap re-run (M1+ / M2 / M4)
├── analysis/
│   ├── reproduce_all_tables_v15.py one command -> Tables 2–8 + Tables S12–S13 -> verification_v15.md
│   ├── paper_tables_v15.json       expected cell values transcribed from manuscript v15.0
│   ├── verification_v15.md         cell-by-cell report of the last clean run (454/454 PASS)
│   ├── make_figures_v15.py         redraws all six v15.0 figures with matplotlib
│   ├── reproduce_all_tables_v14.py previous v14.0 check (454 cells; kept for the record)
│   ├── paper_tables_v14.json       expected cell values transcribed from manuscript v14.0
│   ├── verification_v14.md         cell-by-cell report of the v14.0 clean run (454/454 PASS)
│   ├── make_figures_v14.py         redraws the six v14.0 figures
│   ├── reproduce_all_tables_v13.py previous v13.0 check (Tables 2–8 + Table S12; kept for the record)
│   ├── paper_tables_v13.json       expected cell values transcribed from manuscript v13.0
│   ├── verification_v13.md         cell-by-cell report of the v13.0 clean run (245/245 PASS)
│   ├── make_figures_v13.py         redraws the six v13.0 figures
│   ├── reproduce_all_tables.py     legacy v1.0.1 check (Tables in v10 numbering)
│   └── make_figures.py             legacy two-figure script
├── scripts/
│   └── reproduce_all_tables.py     legacy checklist entry point (wraps analysis/reproduce_all_tables.py)
├── expected/paper_tables_v10.json  expected cell values (legacy v10 numbering)
├── results/                        per-question records and reproduced tables
│   ├── ext/                        expansion-layer per-question records (Table 3)
│   ├── e1/                         retrieval per-question records + e1_v12_bge_small.json
│   ├── e7_cost_20261205/           answer-budget replay and token/latency probe records
│   └── blind_eval_20261205/        H2 blind double-annotation sheets, blank templates, sealed key
├── figures/                        six English vector figures (fig_*_en.pdf) + graphical abstract (PDF/PNG)
└── docs/                           reproduction notes, data dictionary, judging protocol
```

`data/D08` is intentionally absent; see §6.

`src/` modules, in the order the pipeline calls them:

| file | role |
|---|---|
| `retrieval.py` | tokenisation, BM25 (R1), vector recall (R2), keyword rules (R3), reciprocal rank fusion (R4) |
| `pipeline.py` | bounded supplementation loop, per-question gap records, citation constraints, run traces |
| `judge.py` | answer judging (D10): rule-based annotator A, reviewer model as annotator B, and tie-break — the code behind `docs/JUDGING_PROTOCOL.md` |
| `metrics.py` | Recall@k, nDCG@k, full-evidence-group hit rate, EAcc, ErrIns, clue precision |
| `llm.py` | hosted chat client with disk cache, rate limiting and per-call cost logging (D11) |
| `common.py`, `config.py` | paths, JSONL I/O, hashing, traditional–simplified normalisation, runtime settings |
| `exp_common.py` | shared framework for the experiment scripts (data loading, per-company retrievers) |

## 3. Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    POSIX: source .venv/bin/activate
pip install -r requirements.txt

python analysis/reproduce_all_tables_v15.py # v15.0: Tables 2–8 + Tables S12–S13 -> analysis/verification_v15.md
python analysis/make_figures_v15.py         # writes the six v15.0 vector figures to figures/
# Note: the shipped figures/ use the final-submission editorial layout; the script
# above regenerates the numeric content in the earlier v15.0 layout and will
# overwrite the six PDFs if run.
# earlier checks (kept for the record):
python analysis/reproduce_all_tables_v14.py # v14.0: Tables 2–8 + Tables S12–S13 -> analysis/verification_v14.md
python analysis/reproduce_all_tables_v13.py # v13.0: Tables 2–8 + Table S12 -> analysis/verification_v13.md
python scripts/reproduce_all_tables.py      # legacy v1.0.1 check -> results/tables/verification.md
```

Expected console tail of the v15.0 command:

```
VERIFICATION COMPLETE: 454/454 PASSED, 0 FAILED, 0 REFERENCE-ONLY.
```

`analysis/verification_v15.md` lists every cell, its recomputed value and the
manuscript value. The verifier additionally reads the two Table S12 annotation
spreadsheets with `openpyxl`; everything else is standard library. The v14.0
command also ends with 454/454 PASSED, the v13.0 command ends with
`VERIFICATION COMPLETE: 245/245 PASSED, 0 FAILED, 0 REFERENCE-ONLY.`, and the
legacy command ends with
`**All recomputable cells match the manuscript within tolerance.**`

Tolerance follows the manuscript's reporting precision: 0.05 percentage points
for percentages, 0.0015 for ratios, 0.006 for round counts.

## 4. What is reproduced, and how

`python analysis/reproduce_all_tables_v15.py` recomputes **454 cells** of the
v15.0 manuscript from the raw frozen records and compares each one with
`analysis/paper_tables_v15.json` (tolerance = the manuscript's reporting
precision). It exits non-zero if any cell fails; a clean run prints
`VERIFICATION COMPLETE: 454/454 PASSED, 0 FAILED, 0 REFERENCE-ONLY.` and writes
`analysis/verification_v15.md`.

| Manuscript item (v15.0) | Source records | Checks |
|---|---|---:|
| Table 2 — main results by enterprise and by layer/task slice (+ M4 refusal 95% Wilson CI) | `data/D03`, `D09`, `D10`, `data/v7_work/` | 50 |
| Table 3 — page-level expansion (144 / 125 sets: all / MH / XD) + 95% Wilson CIs | `results/ext/expansion_eval_v3_per_question.csv` | 54 |
| Table 4 — retrieval comparison (R1–R4, R2a bge-small-zh-v1.5, union) + 95% Wilson CIs | `results/e1/per_question.jsonl`, `results/e1/e1_v12_bge_small.json` | 33 |
| Table 5 — comparative end-to-end (M1, M2, M3, M4, M1+) + 95% Wilson CIs | `data/D09`, `D10`, `data/v7_work/` | 55 |
| Table 6 — ablation (C, B, G_OFF, NO_DIV, M4, IDEAL) + 95% Wilson CIs | `data/D09`, `D10` | 47 |
| Table 7 — answer budget (b0 / b1 / b2) + 95% Wilson CIs | `data/D09`, `D10`, `results/e7_cost_20261205/replay_*` | 16 |
| Table 8 — stress perturbations | `results/e5/annotations.jsonl`, `data/D10` | 14 |
| Table S12 — H2 blind human double annotation: agreement, auto-judge calibration, false-negative mechanism breakdown, post-stratified estimates + bootstrap 95% CIs | `results/blind_eval_20261205/` (two filled sheets, two blank templates, sealed key) | 40 |
| Table S13 — exact McNemar tests, paired bootstrap 95% CIs and Holm–Bonferroni `p_adj` (e2e / layers / retrieval families) | `data/D09`, `D10`, `results/e1/` | 126 |
| 60-question cost probe (tokens, latency) | `results/e7_cost_20261205/per_question_*.jsonl` | 11 |
| Llama-3.1-8B model-swap replication | `results/x11/paired_tests.json` | 8 |
| Figures 1–6 | `analysis/make_figures_v15.py` (numbers computed from the verified tables) | — |

The v14.0 check (`python analysis/reproduce_all_tables_v14.py` →
`analysis/verification_v14.md`, 454 cells), the earlier v13.0 check
(`python analysis/reproduce_all_tables_v13.py` → `analysis/verification_v13.md`,
245 cells) and the legacy v1.0.1 check
(`python scripts/reproduce_all_tables.py` → `analysis/reproduce_all_tables.py`,
Tables in v10 numbering) are kept for the record and still pass; the v1.0.1
report is `results/tables/verification.md`.

Key definitions (identical to the manuscript):

- **EAcc** — share of the 227 answerable questions whose final record is both
  `correct` and `supported`; the last record per `(question_id, method, config)`
  is used.
- **ErrIns** — share of the 45 insufficient-evidence questions answered with a
  substantive claim.
- **Citation support** — share of answerable questions that produced findings
  and whose `supported` flag is true; the denominator differs by arm.
- **Paraphrase flip** — share of the 45 paraphrase pairs whose `correct` label
  differs from the original question's label at config 1.
- **H2 blind calibration (Table S12)** — the two annotators label the same
  80-item sample (58 answerable + 22 insufficient-evidence items). Agreement is
  raw agreement and Cohen's kappa; auto-judge precision/recall compare the
  automatic M4/config-1 verdict with the human consensus, and the separate
  `correct` / `supported` flags in `blind_key.json` split false negatives into
  citation-support-only, answer-only and both-wrong. Post-stratified estimates
  reweight the consensus items by the automatic stratum sizes among the 227
  answerable questions (120 pass / 107 fail) with a 10,000-draw stratified
  bootstrap 95% CI.
- **Full-group@k** — share of questions whose required pages all appear among
  the top-k retrieved pages, which is the same as recall@k = 1. (The v10.0
  evaluation script reused the top-10 page set for both the @5 and the @10
  column; v10.1 recomputed the criterion and
  `results/ext/expansion_eval_v3_per_question.csv` holds the corrected
  per-question records used by both verifiers.)

## 5. Scope and known limits of the release

- **H2 blind annotation (Table S12).** The two filled 80-item sheets, the two
  blank templates they were filled from and the sealed key are released under
  `results/blind_eval_20261205/`. The key (`h2_20261218/blind_key.json`) maps
  each S-id to its `question_id` and stores the gold `answerability` (from
  `D03`) and the automatic M4/config-1 judgement (`correct`, `supported`, their
  conjunction `auto_eacc`, and `substantive`; from `D10`). It was kept sealed
  while the annotators worked.
- **Legacy v1.0.1 script.** `analysis/reproduce_all_tables.py` (kept for the
  record) predates the v13.0 release and carries over the M1+ row, the clue
  P/R/F1 columns and the interface-call counts from
  `expected/paper_tables_v10.json` as reference values; the v13.0 verifier
  recomputes all of them from the released records.
- **Generation reruns.** `experiments/e2_e4_generation/run_generation.py` can
  regenerate predictions with a local Ollama model or a hosted endpoint, but the
  paper's numbers were produced with the frozen records in `data/D09`; rerunning
  with a different model will not reproduce them exactly. This repository
  therefore ships the records rather than asking reviewers to re-run an LLM.
- **Page-corpus builder.** The script that cut page-level corpora from the
  original PDFs is not included: the underlying PDFs are third-party documents
  that cannot be redistributed. The frozen page corpora themselves are released
  under `data/x1/`.

## 6. Dataset identifiers and the D08 gap

File identifiers (`D01` … `D11`) are the frozen internal identifiers used in the
manuscript and in the archived dataset. `D08` is a reserved slot that is **not
part of the public release**; identifiers were kept stable instead of being
renumbered, and no released file depends on it. The released set is
`D01–D07` and `D09–D11`, plus the X1/X2 corpora.

Archived dataset (ScienceDB, CC BY 4.0):

- DOI: <https://doi.org/10.57760/sciencedb.01d8g>
- CSTR: <https://cstr.cn/31253.11.sciencedb.01d8g>

## 7. Licensing

- **Code** (`src/`, `experiments/`, `analysis/`): MIT, see `LICENSE`.
- **Data and derived records** (`data/`, `results/`, `expected/`): CC BY 4.0,
  see `data/LICENSE_DATA_CC_BY_4.0.txt`.
- Third-party disclosures remain under their publishers' terms; only
  passage-level excerpts required for verification are redistributed.

## 8. Anonymity

Author names, affiliations, funding acknowledgement, e-mail addresses and ORCID
iDs have been removed from code, data and documentation. The Git history is a
single initial commit created for this release, so it contains no identifying
metadata. Please do not attempt to de-anonymise the repository during review.

## 9. Citation

While the manuscript is under review, cite the archived dataset:

```bibtex
@dataset{anon2026bounded,
  title     = {Bounded-Supplementation RAG for Risk Analysis of Science and
               Technology Innovation Enterprises: code and data release},
  author    = {{Anonymous Authors}},
  year      = {2026},
  doi       = {10.57760/sciencedb.01d8g},
  publisher = {Science Data Bank},
  license   = {CC BY 4.0}
}
```

See `CITATION.cff` for the machine-readable form.

## 10. Version history

- **v1.5.0** (2026-12-20) — repository aligned with manuscript v15.0.
  `analysis/reproduce_all_tables_v15.py` + `analysis/paper_tables_v15.json`
  recompute all 454 cells of Tables 2–8 and Supplement Tables S12–S13 from the
  raw frozen records (0 reference-only, 0 hard-coded); the verifier resolves the
  frozen records from the repository root and runs unchanged in both the local
  workspace and a clean clone. `analysis/make_figures_v15.py` redraws the six
  v15.0 vector figures now shipped in `figures/`; the v14.0 and v13.0 verifiers
  are kept for the record. `README.md`, `docs/REPRODUCTION.md`,
  `docs/DATA_DICTIONARY.md` and `SHA256SUMS.txt` updated. Verified on a clean
  clone of tag `v1.5.0`: `454/454 PASSED, 0 FAILED, 0 REFERENCE-ONLY`.
  **2026-12-24 in-place content refresh:** `figures/` updated to the
  final-submission editorial 6-figure set plus the graphical abstract; the
  release version and tag remain `v1.5.0`, and all table/verification data are
  unchanged.
- **v1.4.0** (2026-12-19) — repository aligned with manuscript v14.0.
  `analysis/reproduce_all_tables_v14.py` + `analysis/paper_tables_v14.json`
  recompute all 454 cells of Tables 2–8 and Supplement Tables S12–S13 from the
  raw frozen records (0 reference-only, 0 hard-coded), covering 95% Wilson CIs,
  exact McNemar tests, paired-bootstrap CIs, Holm–Bonferroni-adjusted p-values,
  the H2 post-stratified calibration with the false-negative mechanism split,
  and the Table S13 statistical-test families; `analysis/make_figures_v14.py`
  redraws the six v14.0 vector figures now shipped in `figures/`;
  `blind_key.json` gains `auto_correct` / `auto_supported` (from `D10`, M4,
  config 1). The v13.0 verifier (`analysis/reproduce_all_tables_v13.py`, 245
  cells) and the legacy v1.0.1 check are kept for the record. `src/judge.py`
  and `experiments/e1_retrieval_comparison/run_e1_bge_small.py` remain the
  adapted repository versions; `SHA256SUMS.txt` regenerated. Verified on a
  clean clone of tag `v1.4.0`: `454/454 PASSED, 0 FAILED, 0 REFERENCE-ONLY`.
- **v1.3.0** (2026-12-18) — repository aligned with manuscript v13.0.
  `analysis/reproduce_all_tables_v13.py` + `analysis/paper_tables_v13.json`
  recompute all 245 cells of Tables 2–8 and Table S12 from the raw frozen records
  (0 reference-only, 0 hard-coded); `analysis/make_figures_v13.py` redraws the six
  vector figures now shipped in `figures/`; added `data/v7_work/` (M1+ records),
  `results/e1/e1_v12_bge_small.json`, the `results/e7_cost_20261205/` cost-probe
  and replay records, the `results/blind_eval_20261205/` H2 annotation sheets and
  sealed key, and `experiments/e1_retrieval_comparison/run_e1_bge_small.py`.
  Verified on a clean copy: `245/245 PASSED, 0 FAILED, 0 REFERENCE-ONLY`.
  `src/judge.py` remains the v1.0.1 module; `requirements.txt` lists `openpyxl`;
  `SHA256SUMS.txt` regenerated.
- **v1.0.1** (2026-12-14) — Table 6 recomputed under the corrected full-group@k
  criterion and the expected values updated; `results/ext/expansion_eval_v3_per_question.csv`
  added; `src/judge.py` (rule annotator + reviewer model + tie-break) added;
  `analysis/make_figures.py` replaced by the actual source of the two manuscript
  figures; missing `import sys` in `experiments/x1_page_level/run_two_arms.py`
  fixed; the environment-variable prefix is now the neutral `RAG_` (the previous
  project-specific prefix is gone, 0 occurrences left); module docstrings, comments,
  CLI help and log strings translated to English, with prompt and data strings
  left in Chinese; default output filenames are now ASCII as well. The whole tree
  passes `python -m compileall` and `python -m pyflakes` with no findings.
- **v1.0** (2026-12-12) — first anonymised submission release.
