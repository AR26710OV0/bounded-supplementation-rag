# Bounded-Supplementation RAG — code and data release

Reference implementation and frozen evaluation data for the manuscript
*Multi-Source Evidence Retrieval with Citation Constraints for Risk Analysis of
Science and Technology Innovation Enterprises* (submitted to *Journal of
Information Science*).

The repository is **anonymised for double-blind review**. It reproduces every
recomputable number in Tables 2–6 of the manuscript and redraws the two
schematic figures, without network access and without any API key. The
one-command table check is offline; only the optional model-backed reruns need
the embedding or generation stack.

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
│   ├── x1/                  page-level corpora and questions (125 / 144 / 272)
│   ├── x2/                  120 perturbed pairs for the robustness run
│   ├── e5/                  75 pairs: 45 paraphrases + 30 stress perturbations
│   └── LICENSE_DATA_CC_BY_4.0.txt
├── experiments/
│   ├── e1_retrieval_comparison/    Table 2: BM25 / vector / rules / fusion
│   ├── e2_e4_generation/           generation runner (M1–M4, B, C, G_OFF, NO_DIV)
│   ├── e5_stress/                  45 paraphrase + 30 stress evaluation
│   ├── x1_page_level/              page-level retrieval over three question sets
│   ├── x2_robustness/              perturbation pairs, rule layer, aggregation
│   ├── x3_bm25_single/             BM25-only four-arm control
│   └── x11_model_swap/             model-swap re-run (M1+ / M2 / M4)
├── analysis/
│   ├── reproduce_all_tables.py     one command -> Tables 2–6 + verification.md
│   └── make_figures.py             redraws both figures with matplotlib
├── scripts/
│   └── reproduce_all_tables.py     checklist entry point (wraps analysis/)
├── expected/paper_tables_v10.json  expected cell values transcribed from the manuscript
├── results/                        per-question records and reproduced tables
│   └── ext/                        expansion-layer per-question records (Table 6)
├── figures/                        fig_framework_en.*, fig_pipeline_en.*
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

python scripts/reproduce_all_tables.py      # checklist entry point -> results/tables/
python analysis/make_figures.py             # writes figures/
```

Expected console tail of the first command:

```
**All recomputable cells match the manuscript within tolerance.**
```

`results/tables/verification.md` lists every cell, its reproduced value and
whether it was recomputed or carried over as a reference value.

Tolerance follows the manuscript's reporting precision: 0.05 percentage points
for percentages, 0.0015 for ratios, 0.006 for round counts.

## 4. What is reproduced, and how

| Manuscript item | Source records | Script | Status |
|---|---|---|---|
| Table 2 — retrieval comparison (R1–R4) | `data/D01`, `D02`, `D04` | `experiments/e1_retrieval_comparison/run_e1.py` → `analysis/reproduce_all_tables.py` | all 16 cells recomputed |
| Table 3 — main results and ablations | `data/D09`, `D10` | `analysis/reproduce_all_tables.py` | EAcc, ErrIns and citation support recomputed for M1–M4, B, C, G_OFF, NO_DIV; **M1+ row and the Clue P/R/F1 columns are reference values** (see §5) |
| Table 4 — answer budget | `data/D09` (`trace.rounds`, `trace.calls`) | `analysis/reproduce_all_tables.py` | answer rounds and generation calls recomputed; interface calls are reference values |
| Table 5 — stress perturbations | `data/e5/pairs_75.jsonl`, `results/e5/*` | `experiments/e5_stress/analyze_stress.py`; aggregated by `analysis/reproduce_all_tables.py` | all 12 stress cells recomputed; 45-pair paraphrase flip rates 11.1/13.3 recomputed from `correct`-label changes |
| Table 6 — page-level expansion (144 / 125) | `results/ext/expansion_eval_v3_per_question.csv` | `analysis/reproduce_all_tables.py` | all 24 cells recomputed (recall@5, recall@10, full-group@5 %, full-group@10 %) |
| Figures 1–2 | — | `analysis/make_figures.py` | redrawn from the manuscript layout |

Key definitions (identical to the manuscript):

- **EAcc** — share of the 227 answerable questions whose final record is both
  `correct` and `supported`; the last record per `(question_id, method, config)`
  is used.
- **ErrIns** — share of the 45 insufficient-evidence questions answered with a
  substantive claim.
- **Citation support** — share of answerable questions with findings whose
  `supported` flag is true; denominators differ by arm (193 / 224 / 222 / 222 /
  181 / 223) and are printed in `verification.md`.
- **Paraphrase flip** — share of the 45 paraphrase pairs whose `correct` label
  differs from the original question's label at config 1; 5/45 (M1) and 6/45
  (M4), i.e. 11.1% and 13.3%.
- **Full-group@k** — share of questions whose required pages all appear among
  the top-k retrieved pages, which is the same as recall@k = 1. The v10.0
  evaluation script reused the top-10 page set for both the @5 and the @10
  column, so the released `@5` column of Table 6 was in fact an @10 value. The
  values were recomputed with the corrected criterion and the v10.1 manuscript
  reports 25.0 / 26.2 / 21.6 % (@5) and 41.0 / 37.4 / 51.4 % (@10) for the 144
  set and 36.0 / 39.5 / 30.6 % (@5) and 48.0 / 50.0 / 44.9 % (@10) for the 125
  set. This repository now reproduces those values from
  `results/ext/expansion_eval_v3_per_question.csv`; the older
  `results/ext/expansion_*.json` summaries keep the v2 columns and are no longer
  used for Table 6.

## 5. Scope and known limits of the release

- **M1+ row of Table 3.** The per-question M1+ run is not part of the released
  prediction file (`D09` contains M1, M2, M3, M4, B, C, G_OFF, NO_DIV, M4_b1 and
  IDEAL only). Its values are carried over from `expected/paper_tables_v10.json`
  and marked `reference` in `verification.md`.
- **Clue precision / recall / F1.** These columns come from a human clue-coding
  sheet that is not redistributable at passage level; they are reference values.
- **Interface calls (Table 4).** The manuscript counts generation calls plus 152
  verbatim re-check calls. Only generation calls are present in the run trace, so
  interface calls are reference values.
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
