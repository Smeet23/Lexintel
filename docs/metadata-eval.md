# Metadata extraction: evaluation

Run on 30 Nov 2026 with `apps/api/benchmarks/metadata_eval.py`. Model: Codex (`codex:gpt-6.2-sol`, low reasoning effort) through the local answer service. PDFs were read from their text layer only: no OCR and no layout model, which production uses. Scanned or badly encoded pages therefore count as unreadable here.

## Sets

| Set | Documents | Labels |
| --- | ---: | --- |
| Development (`dev.json`) | 10 | 4 Supreme Court of India judgments (downloaded and pinned), 2 test matters, 4 existing benchmark fixtures; core fields hand-labelled |
| Held-out (`heldout.json`) | 26 | Synthetic Indian, US and UK documents for every type, with planted distractors; every common and type field labelled |
| Gujarat corpus | 49 | India Code acts, rules and notifications; family only (act/rules vs notification), because the file-to-index manifest was not kept |

A separate author wrote the held-out documents and labels without seeing the extraction code. They are synthetic. Real documents are messier, especially scans.

## Results

| | Original extractor | Rules (v1) | Rules + model (v1) |
| --- | ---: | ---: | ---: |
| Held-out type accuracy | 10/26 | 25/26 | **26/26** |
| Held-out field precision | 81% (22/27) | 86% (179/209) | **88% (383/435)** |
| Held-out field recall | 5% (22/453) | 40% (179/453) | **85% (383/453)** |
| Development type accuracy | 10/10 | 10/10 | 10/10 |
| Development field precision / recall | 68% / 40% | 100% / 100% | 96% / 99% |
| Gujarat family accuracy | 10/49 | 44/49 | not run |
| Evidence spans matching page text | 100% | 100% | 100% (465/465) |

Model time was about 20–60 seconds per document. A document whose type the rules are unsure of costs one more call.

**How the held-out numbers were obtained.** The first held-out run used rules that had only been developed on the development set:

| First held-out run | Type accuracy | Field precision | Field recall |
| --- | ---: | ---: | ---: |
| Rules only | 22/26 | 82% | 36% |
| Rules + model | 22/26 | 83% | 80% |

After that run, I read its errors and made general fixes. None of the fixes copies a phrase from one document:

- address lines are no longer taken as party names;
- blank case numbers ("No. ____ of 2024") are rejected;
- witnesses are excluded from signatories;
- the first heading decides the type when an attachment's wording outscores it;
- "our client" is recognized as well as "my client";
- offer-letter subject lines and long all-caps titles are recognized;
- caption values take precedence over model additions.

The final held-out figures are therefore optimistic. The development and Gujarat sets confirm the fixes caused no regressions there; they are not independent evidence. A new, unseen set is needed for an unbiased number.

## Where it is weak (held-out, rules + model)

| Field | Precision | Recall | Why |
| --- | ---: | ---: | --- |
| `jurisdiction` | 100% | 58% | Only set when a court, government or governing-law clause names it; never guessed from addresses, by design |
| `parties` | 74% | 92% | The model adds secondary people (proprietors, executors, the advocate) the labels leave out |
| `document_identifiers` | 75% | 57% | Unclear boundary between a document's own reference numbers and its case numbers |
| `title` | 73% | 70% | Labels use the cause title for court documents; extraction keeps headings such as "INTERIM APPLICATION … NO." |
| `term`, `consideration`, `response_deadline` | 0–57% | 0–80% | Durations and amounts phrased conditionally ("within 15 days of receipt", fee schedules) |
| `rent`, `interest_rate`, `notice_period`, `confidentiality_period`, `security` | – | 0% | One labelled example each, each missed; too few to judge |

The rest of the 76 scored fields are listed per field in the report the script prints.

## Reproduce

```bash
cd apps/api
PYTHONPATH=src uv run --locked python benchmarks/metadata_eval.py --split all            # rules only
pnpm dev:answer &                                                                          # from the repo root
PYTHONPATH=src uv run --locked python benchmarks/metadata_eval.py --split heldout --model http://127.0.0.1:8002 --verbose
```

Model replies are cached in `.cache/metadata-model/`, keyed by the prompt. Delete that folder to call the model again.
