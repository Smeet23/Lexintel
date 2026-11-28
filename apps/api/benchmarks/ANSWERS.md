# Grounded-answer benchmark

Ask AI now writes an answer from the five ranked passages using a local open-weight model, `mlx-community/Qwen3-4B-Instruct-2507-4bit` on Apple MLX. Every claim must cite a passage and quote it. Code then checks the quote against the cited passage and drops any claim that fails. No hosted model or paid API was used.

The [answer suite](answers.json) extends the 30 held-out and 20 Google v. Oracle retrieval questions with reference answers and 1–3 required facts each. Each fact carries an exact evidence string from the gold passage, which [check_answers.py](check_answers.py) validates against the parsed corpus. The suite adds 20 questions that the matter cannot answer: 10 absent facts, 6 false premises and 4 questions about the other matter.

## Results

The run went end to end through `POST /matters/{id}/ask` with hybrid retrieval, MiniLM reranking, the top five passages and greedy decoding.

| | Held-out (30) | Google v. Oracle (20) | Total (50) |
| --- | ---: | ---: | ---: |
| Correct (manual grade) | 25 | 12 | 37 |
| Partly correct | 0 | 2 | 2 |
| Wrong | 1 | 2 | 3 |
| Declined | 4 | 4 | 8 |
| All required facts quoted from the gold passage (automatic) | 23 | 7 | 30 |
| Gold evidence in the top five passages | 26 | 7 | 33 |

| Unanswerable (20) | Result |
| --- | ---: |
| Declined | 17 |
| Corrected the false premise | 1 (UH06) |
| Answered wrongly | 2 (UO01, UO06) |

Citation validity was 45/50: every displayed citation is a real quote, and the five quotes that did not match their passage were dropped. Warm latency was 5.5 s at p50 and 11.3 s at p95, measured through the API. The run used 84,740 local tokens and zero paid tokens.

The automatic score counts a fact only when a verified quote overlaps the labelled evidence passage. That rule undercounts Google v. Oracle. In O01, O02, O03, O06, O08 and O09, the correct answer quotes a later opinion or brief that restates the fact, not the original filing. The manual grade accepts those answers. A lawyer would still want the primary filing, which is a retrieval problem: the gold passage reached the top five for only 7 of 20 Oracle questions.

## Failures

- **Verified quote, wrong claim.**
  - R4 answered a Ram Kumar question from the Chellammal judgment.
  - O07 reversed the 2012 verdict.
  - O16 read "petition for a writ of certiorari" on a brief's cover as the relief Oracle requested.
  - UO01 claimed the foreperson's name was illegible.
  - UO06 repeated the false premise that the jury rejected fair use.

  In each case the quote is genuine, but the claim does not follow from it. The quote check proves the text exists. It does not prove the claim.
- **Correct evidence present, answer declined.** D2 declined, and O14 was dropped for a fabricated quote. R1, C2 and P5-H declined because their evidence was not retrieved, which is the right behaviour for the retrieval miss.

## Next steps, by expected gain

1. Add a local claim-to-quote entailment check, using an NLI cross-encoder or a second constrained pass of the same model, so that a genuine but irrelevant quote cannot support a claim. This targets four of the five wrong answers.
2. Use filing-aware scoped retrieval for multi-filing matters ([FILING_RETRIEVAL.md](FILING_RETRIEVAL.md)). On Oracle, 13 of 20 gold passages missed the top five.
3. Check document identity: when the question names a case or party, prefer passages from that document. This targets R4.

## Reproduce

```bash
pnpm dev:answer            # host, Apple Silicon; weights in the local Hugging Face cache
docker compose up -d db api ranking
cd apps/api
python3 benchmarks/check_answers.py --corpus <dir with exported chunks>
PYTHONPATH=src uv run --locked python benchmarks/answer_eval.py --output /tmp/answers.json
```
