# Judging protocol

Every answer in `data/D09_predictions.jsonl` is paired with a judged record in
`data/D10_annotations.jsonl`. The judging combines a programmatic rule layer, an
LLM judge and a human tie-break; the three signals are stored separately
(`rule`, `llm`, `tiebreak`) so that the final label can be re-derived or audited.

## 1. Gold tuple

Each question has a gold claim (`D04_gold_evidence.jsonl`) with:

- `subject` — the entity the claim is about;
- `period` — reporting period;
- `amounts` — numeric values with units;
- `direction` — increase / decrease / pending / completed;
- `status` — event completion state;
- `required_qualifiers` — hedges or scope words that must survive into the answer
  (e.g. "planned", "as of", "preliminary").

## 2. Three signals

| Field | Source | What it captures |
|---|---|---|
| `rule` | programmatic checks in `src/pipeline.py` | numeric hit within tolerance, currency/unit consistency, qualifier presence, citation identifier validity |
| `llm` | LLM judge | whether the answer expresses the gold claim (entity, period, direction, amount) |
| `tiebreak` | human reviewer | adjudication when rule and judge disagree, or when the judge is uncertain |

`rule_missing` marks cases the rule layer cannot decide (e.g. a qualifier that has
no numeric anchor); `disagree` marks rule/judge conflicts that required a
tie-break.

## 3. Three labels

| Label | Definition | Used for |
|---|---|---|
| `correct` | the answer matches the gold claim on entity, period, direction and amount (within tolerance) | EAcc numerator |
| `supported` | every retained finding is backed by a retrieved passage containing the claimed number or qualifier; `False` if any finding fails; `None` if no finding was produced | EAcc conjunction and citation support |
| `substantive` | the answer asserts a claim instead of refusing | ErrIns numerator |

`EAcc` counts a question only when `correct == True` **and**
`supported is not False`. A correct answer built on an unsupported citation is
therefore not counted as evidence-supported accuracy.

## 4. Aggregation rules

- One record per `(question_id, method, config)`; when re-runs exist, the last
  record of `config == 1` is used (the frozen pipeline).
- EAcc denominator: 227 answerable questions.
- ErrIns denominator: 45 insufficient-evidence questions.
- Citation support denominator: answerable questions that produced at least one
  finding; it differs by arm and is reported in `results/tables/verification.md`
  (193 / 224 / 222 / 222 / 181 / 223).

## 5. What is not released

The per-finding human clue labels (precision/recall/F1 of risk clues) come from a
separate coding sheet that cannot be redistributed at passage level. Those three
columns are reference values in `results/tables/table3_main.csv`.
