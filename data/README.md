# `data/` — released dataset

This directory is the frozen dataset snapshot used for every number in the
manuscript. It is derived from the archived ScienceDB release
(<https://doi.org/10.57760/sciencedb.01d8g>), plus the page-level corpora and
perturbation pairs used by the X-series experiments. For anonymous review, local
build paths were replaced with relative paths and author-identifying metadata was
removed; questions, gold claims, passage text and numeric records are unchanged.
The DOI release remains the authoritative version.

| File | Records | Role |
|---|---|---|
| `D01_source_manifest.jsonl` | 252 | document manifest with provenance and checksums |
| `D02_passages.jsonl` | 9,434 | passage-level corpus (25 MB) |
| `D03_questions.jsonl` | 586 | question bank with dimension, task type, split |
| `D04_gold_evidence.jsonl` | 586 | gold claim tuples and gold evidence sets |
| `D05_graph_snapshot.jsonl` | 227 | audited relation-graph edges |
| `D06_supplement_manifest.jsonl` | 19 | per-enterprise supplementation documents |
| `D07_run_manifest.jsonl` | 4 | frozen run manifests (models, configs, snapshot) |
| `D09_predictions.jsonl` | 5,894 | per-question generation records and traces |
| `D10_annotations.jsonl` | 5,894 | judged records (`correct` / `supported` / `substantive`) |
| `D11_cost_log.jsonl` | 5,125 | per-call latency and token cost |
| `x1/pages_*.jsonl` | 2,357 / 1,020 / 2,028 | page-level corpora for 125 / 144 / 272 |
| `x1/questions_*.jsonl` | 125 / 144 / 317 | matching questions and gold pages |
| `x2/pairs_120.*` | 120 | perturbed pairs for the robustness run |
| `e5/pairs_75.jsonl` | 75 | 45 paraphrases + 30 stress pairs behind Table 5 |

## D09 / D10 append-only convention

`D09_predictions.jsonl` and `D10_annotations.jsonl` are append-only logs:

- the key is `(question_id, method, config)`, with `config` in `1..3`;
- a re-run appends new rows and never rewrites earlier ones, so the file preserves
  the full generation history;
- all analyses use the **last row with `config == 1`** for a key; configs 2 and 3
  are sensitivity re-runs and are not pooled;
- `D10` mirrors `D09` one-to-one by the same key, so a judgment can always be
  traced back to the exact prediction it scored.

## Why the numbering skips D08

`D08` is a reserved identifier from the internal working set. It is not part of
the public release; the numbering was kept stable rather than renumbered, and no
released file depends on it. The public sequence is D01–D07 and D09–D11.

## Integrity

`SHA256SUMS.txt` in the repository root lists every file with its SHA-256. Verify
with:

```bash
# Linux / macOS
sha256sum -c SHA256SUMS.txt
# Windows PowerShell
Get-Content SHA256SUMS.txt | ForEach-Object { $h,$p = $_ -split '\s+',2; (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash -eq $h }
```

## License

CC BY 4.0, see `LICENSE_DATA_CC_BY_4.0.txt`. Passage text is quoted from public
disclosures for research verification only; the original documents remain under
their publishers' terms.
