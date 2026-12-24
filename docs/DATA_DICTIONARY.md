# Data dictionary

All JSON Lines files are UTF-8, one object per line. `company_id` is an opaque
four-letter key (e.g. `yckj`); company names appear only inside verbatim passage
text, never as a linking field in the released metadata.

File sizes and record counts are those of the release snapshot.

## Main release

### `D01_source_manifest.jsonl` — 252 documents

| Field | Type | Meaning |
|---|---|---|
| `doc_id` | str | document key (`<company_id>-dNNN`) |
| `company_id` | str | enterprise key |
| `code` | str | stock code |
| `split` | str | `dev` / `test` |
| `title` | str | document title |
| `publisher`, `source_type` | str | publisher and document type (announcement, annual report, research note, media) |
| `url`, `pub_date`, `fetch_time` | str | provenance and timestamps |
| `real_or_simulated` | str | currency of the document (`真实` = genuine public filing) |
| `pages`, `n_passages`, `bucket` | int/str | document size and topic bucket |

### `D02_passages.jsonl` — 9,434 passages

| Field | Type | Meaning |
|---|---|---|
| `passage_id` | str | `<doc_id>-pNNN` |
| `doc_id`, `company_id` | str | parent document |
| `page`, `block` | int | page number and block index inside the page |
| `char_span` | [int,int] | character offsets in the page text |
| `text` | str | verbatim passage |
| `index_text` | str | traditional→simplified, whitespace-normalised text used for indexing |
| `parse_status`, `chunk_version` | str | parser status and chunking version |
| `content_sha256` | str | checksum of `text` |
| `doc_title`, `source_type`, `pub_date` | str | denormalised document metadata |

### `D03_questions.jsonl` — 586 questions

| Field | Type | Meaning |
|---|---|---|
| `question_id` | str | `qNNN` |
| `company_id`, `company` | str | target enterprise |
| `as_of_date` | str | information cutoff for the question |
| `question` | str | question text |
| `dimension` | str | one of the seven planning dimensions |
| `task_type` | str | `single-hop`, `multi-hop`, `cross-document`, `relation`, … |
| `split` | str | `dev` / `test` |
| `answerability` | str | `initial` / `supplement` / `insufficient` |
| `flags` | list | perturbation / control flags |

The 272-question evaluation set and the 125/144 expansion sets are subsets,
released with their page corpora under `x1/`.

### `D04_gold_evidence.jsonl` — 586 gold claims

| Field | Type | Meaning |
|---|---|---|
| `gold_claim_id`, `question_id` | str | keys |
| `subject`, `period`, `claim`, `direction` | str | claim tuple used by the judge |
| `amounts` | list | numeric values with units |
| `status` | str | completion status of the underlying event |
| `required_qualifiers` | list | qualifiers that must survive into the answer |
| `answerability` | str | copied from the question |
| `gold_sets` | dict | gold passage/page sets per granularity |
| `boundary`, `relation_tail` | str | scope boundary or relation target |

### `D05_graph_snapshot.jsonl` — 227 audited edges

| Field | Meaning |
|---|---|
| `edge_id`, `company_id` | keys |
| `head`, `tail`, `relation`, `direction` | edge tuple |
| `evidence_pid` | supporting passage |
| `audit_status` | `approved` / `pending` / `rejected` |
| `source_doc`, `visible_asof`, `snapshot` | provenance and as-of visibility |
| `dataset_layer`, `related_question_ids` | layer tag and linked questions |

### `D06_supplement_manifest.jsonl` — 19 enterprises

Documents added in the supplementation stage (`D0_docs`, `Dplus_docs`) and the
replayed queries per company.

### `D07_run_manifest.jsonl` — 4 frozen runs

`manifest_tag`, `frozen_at`, `gen_model`, `judge_model`, `embed_model`,
`tokenizer`, `configs`, `methods`, `notes`, `data_snapshot`. This is the record
that pins the paper's numbers to specific models and a specific data snapshot.

### `D09_predictions.jsonl` — 5,894 generation records

| Field | Meaning |
|---|---|
| `question`, `question_id`, `company_id` | question identity |
| `method` | `M1`, `M2`, `M3`, `M4`, `M4_b1`, `B`, `C`, `G_OFF`, `NO_DIV`, `IDEAL` |
| `config` | 1–3, re-run index |
| `answer` | final answer text |
| `findings` | retained findings, each with `text` and `evidence` (verbatim quote) |
| `rejected`, `downgraded`, `missing`, `insufficient` | pipeline decisions and gap records |
| `parse_fail` | whether the generator output could not be parsed |
| `trace` | per-question trace: `rounds`, `calls`, retrieved passage ids, token counts |
| `idx2pid` | mapping from context index to `passage_id` |

### `D10_annotations.jsonl` — 5,894 judged records

One row per `(question_id, method, config)`:

| Field | Meaning |
|---|---|
| `correct` | answer matches the gold claim |
| `supported` | every finding is backed by a retrieved passage; `None` when no finding |
| `substantive` | answer asserts a claim rather than refusing |
| `rule_missing`, `disagree` | rule-layer flags |
| `rule`, `llm`, `tiebreak` | the three judging signals (programmatic rule, LLM judge, human tie-break) |

### `D11_cost_log.jsonl` — 5,125 calls

`model`, `latency_s`, `prompt_tokens`, `completion_tokens`, `meta`, `ts`.

## Page-level corpora (`x1/`)

| File | Records | Fields |
|---|---|---|
| `pages_125.jsonl` | 2,357 pages | `page_id`, `doc_id`, `page`, `company`, `text` |
| `pages_144.jsonl` | 1,020 pages | same |
| `pages_272.jsonl` | 2,028 pages | same |
| `questions_125.jsonl` | 125 | `qid`, `company`, `question`, `gold_pages`, `task_type`, `answerability`, `split` |
| `questions_144.jsonl` | 144 | same |
| `questions_272.jsonl` | 317 rows (272 test + 45 dev) | same |

`page_id` is `<doc_id>#pNN`, where `NN` is the 1-based page number.

## Perturbation pairs (`x2/`)

`pairs_120.jsonl` / `pairs_120.csv` — 120 pairs, one per row:

`pair_id`, `class`, `kind`, `base_qid`, `company_id`, `company`, `task_type`,
`answerability`, `base_question`, `perturbed_question`, `gold_claim`,
`gold_amounts`, `gold_period`, `gold_subject`.

`class` stores the perturbation family as a Chinese label: `主体替换` (subject
substitution), `币种单位变更` (currency/unit change), `报告期间错位`
(reporting-period shift), `预计完成混淆` (planned vs completed), `方向反转与缺边`
(direction reversal / missing edge), `待审核状态忽略` (pending-status oversight).
`kind` is the finer-grained template name.

## Stress pairs (`e5/`)

`pairs_75.jsonl` — 75 pairs:

- 45 `paraphrase` pairs (same question, synonymous wording);
- 30 `stress` pairs, six types × 5.

Fields: `pair_id`, `scope` (`paraphrase` / `stress`), `type`, `base_qid`,
`base_question`, `variant_question`. Each pair is answered by M1 and M4, giving
150 records in `results/e5/predictions.jsonl` and `annotations.jsonl`. Stress rows
are judged with an `error` flag (True = perturbation fooled the model); paraphrase
rows use `correct`.

## D09 / D10 append-only rule

Both files are append-only logs keyed by `(question_id, method, config)` with
`config` in `1..3`. Re-runs append rows instead of overwriting; analyses take the
last row with `config == 1`. `D10` mirrors `D09` one-to-one on the same key.

## Results (`results/`)

| Directory | Content |
|---|---|
| `e1/` | per-question retrieval records for R1–R4 (+ `e1_v12_bge_small.json`, the R2a arm) |
| `e5/` | stress-perturbation records and summary |
| `ext/` | `expansion_eval_v3_per_question.csv` — per-question page-level expansion records (Table 3 in v13.0; Table 6 in the v10 numbering); `expansion_144.json`, `expansion_125.json` keep the v2 summaries and are no longer used |
| `e7_cost_20261205/` | answer-budget replays and the 60-question cost probe (Table 7 and cost numbers) |
| `blind_eval_20261205/` | H2 blind human double annotation: blank templates, filled sheets, sealed key (Table S12) |
| `x1/` | per-question page-level records and per-dataset summary |
| `x2/` | `raw_per_question.jsonl`, `per_pair.csv`, `summary.json` |
| `x3/` | `per_question.csv`, `by_layer.csv`, `paired_tests.json` |
| `x11/` | same layout as `x3/` |
| `tables/` | reproduced Tables 2–6 and `verification.md` (legacy v1.0.1 check) |

## Expected values (`expected/paper_tables_v10.json`)

Cell values transcribed from the manuscript (v10.0), keyed by table, row and
column, with a `provenance` flag: `recomputed` or `reference`.

## v13.0 additions

| Path | Content |
|---|---|
| `data/v7_work/M1full_config1.jsonl` | 272 M1+ predictions (config 1), same schema as `D09` |
| `data/v7_work/M1full_config1.ann.jsonl` | 272 M1+ annotations, same schema as `D10` |
| `results/e1/e1_v12_bge_small.json` | R2a bge-small-zh-v1.5 arm: `summary` + `per_question` (top-10 passage ids per question) |
| `results/e7_cost_20261205/per_question_{M1full,M2,M4}.jsonl` | 60-question token/latency probe: `prompt_tokens`, `completion_tokens`, `latency_s` per question |
| `results/e7_cost_20261205/replay_{M2,M4_b1,m4}_per_question.jsonl` | answer-budget replay records: `answer_calls`, `verbatim_calls` per question |
| `results/blind_eval_20261205/templates/annotator_{A,B}_blank.xlsx` | blank 80-item annotation sheets handed to the two annotators (columns A–E fixed) |
| `results/blind_eval_20261205/h2_20261218/annotator_{A,B}_filled.xlsx` | the two returned sheets: F = answer agrees with the gold claim (是/否/无法判断), G = cited evidence supports the answer (是/否/无引用/无法判断), H = free-text note |
| `results/blind_eval_20261205/h2_20261218/blind_key.json` | sealed key: S-id → `question_id`, gold `answerability`, automatic M4/config-1 `auto_eacc` / `auto_substantive` (v13.0), plus `auto_correct` / `auto_supported` (from `D10`, v14.0) |
| `analysis/paper_tables_v13.json` | expected cell values transcribed from manuscript v13.0 |
| `analysis/verification_v13.md` | cell-by-cell report of the clean run (245/245 PASS) |

## v14.0 additions

| Path | Content |
|---|---|
| `analysis/paper_tables_v14.json` | expected cell values transcribed from manuscript v14.0 (454 checks, Tables 2–8 + Tables S12–S13) |
| `analysis/verification_v14.md` | cell-by-cell report of the clean run (454/454 PASS) |
| `results/blind_eval_20261205/h2_20261218/blind_key.json` | each of the 80 items gains `auto_correct` and `auto_supported` (D10, M4, config 1) for the Table S12 false-negative mechanism breakdown |
| `figures/fig_*_en.pdf` | the six v14.0 vector figures (same filenames as v13.0) |

No new data files are required: the v14.0 verifier reuses the frozen records
already released with v1.3.0 (`data/v7_work/`, `results/e1/`, `results/ext/`,
`results/e7_cost_20261205/`, `results/e5/`, `results/x11/` and
`results/blind_eval_20261205/`).

## v15.0 additions

| Path | Content |
|---|---|
| `analysis/paper_tables_v15.json` | expected cell values transcribed from manuscript v15.0 (454 checks, Tables 2–8 + Tables S12–S13) |
| `analysis/verification_v15.md` | cell-by-cell report of the clean run (454/454 PASS) |
| `figures/fig_*_en.pdf` | the six vector figures (same filenames as v14.0; refreshed in place to the final-submission editorial layout) |
| `figures/fig_graphical_abstract_en.pdf` / `.png` | graphical abstract (vector PDF and 300 dpi PNG) |

No new data files are required: the v15.0 verifier reuses the same frozen
records as v14.0, and `analysis/reproduce_all_tables_v15.py` resolves them from
the repository root without modification.
