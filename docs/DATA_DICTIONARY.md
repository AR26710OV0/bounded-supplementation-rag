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
| `e1/` | per-question retrieval records for R1–R4 |
| `e5/` | stress-perturbation records and summary |
| `ext/` | `expansion_eval_v3_per_question.csv` — per-question page-level expansion records (Table 6 source); `expansion_144.json`, `expansion_125.json` keep the v2 summaries and are no longer used for Table 6 |
| `x1/` | per-question page-level records and per-dataset summary |
| `x2/` | `raw_per_question.jsonl`, `per_pair.csv`, `summary.json` |
| `x3/` | `per_question.csv`, `by_layer.csv`, `paired_tests.json` |
| `x11/` | same layout as `x3/` |
| `tables/` | reproduced Tables 2–6 and `verification.md` |

## Expected values (`expected/paper_tables_v10.json`)

Cell values transcribed from the manuscript (v10.0), keyed by table, row and
column, with a `provenance` flag: `recomputed` or `reference`.
