# Grounded-answer benchmark

Ask AI writes an answer from the five ranked passages through the Codex CLI on the host, using its signed-in subscription (`codex exec`, low reasoning effort, read-only sandbox, JSON schema). Every claim must cite a passage and quote it. Code then checks the quote against the cited passage and drops any claim that fails. If no claim survives, the answer declines. No API key or per-token billing is involved.

The [answer suite](answers.json) extends the 30 held-out and 20 Google v. Oracle retrieval questions with reference answers and 1–3 required facts each. Each fact carries an exact evidence string from the gold passage, which [check_answers.py](check_answers.py) validates against the parsed corpus. The suite adds 20 questions that the matter cannot answer: 10 absent facts, 6 false premises and 4 questions about the other matter.

## Results

The run went end to end through `POST /matters/{id}/ask` with hybrid retrieval, MiniLM reranking and the top five passages. Every answer was graded by hand against the reference.

| Answerable | Held-out (30) | Google v. Oracle (20) | Total (50) |
| --- | ---: | ---: | ---: |
| Correct | 26 | 19 | 45 |
| Wrong | 0 | 0 | 0 |
| Declined | 4 | 1 | 5 |
| All required facts quoted from the gold passage (automatic) | 25 | 5 | 30 |

| Unanswerable (20) | Result |
| --- | ---: |
| Declined (absent fact or other matter) | 14 of 14 |
| Corrected the false premise | 5 of 6 |
| Declined a false premise | 1 of 6 |
| Answered wrongly | 0 |

Citation validity was 74/74: every quote the model gave matched its cited passage. Latency through the API was 9.4 s at p50 and 21.5 s at p95.

Four of the five declined answerable questions (R1, R4, C2, P5-H) are retrieval misses. The passage that answers each one was not in the top five, and declining was the right behaviour given what was retrieved. O16 declined although Oracle's brief was retrieved: the passage shown was the cover page, not the conclusion.

The automatic score counts a fact only when a verified quote overlaps the labelled gold passage. That rule undercounts Google v. Oracle. Most of the correct Oracle answers quote a later opinion, appendix or brief that restates the fact, not the original filing. An example is the 2016 verdict, which is cited through Google's merits brief. A lawyer would want the primary filing. The gold passage reached the top five for only 7 of 20 Oracle questions, so that is a retrieval problem.

## Earlier local-model run (removed)

A first run used `Qwen3-4B-Instruct` on Apple MLX with the same pipeline. It scored 37 of 50 correct with 3 wrong, and it answered 2 of the 20 unanswerable questions wrongly. Its wrong answers all quoted genuine text that did not support the claim. That path has been removed.

## Next steps

1. Use filing-aware scoped retrieval for multi-filing matters ([FILING_RETRIEVAL.md](FILING_RETRIEVAL.md)) so that answers cite the primary filing and the four retrieval misses are recovered.
2. Prefer passages from the document a question names, such as a case name or party.
3. Reduce latency: p95 is about 21 s per question through Codex.

## Reproduce

```bash
codex login                 # once
pnpm dev:answer             # host
docker compose up -d db api ranking
cd apps/api
python3 benchmarks/check_answers.py --corpus <dir with exported chunks>
PYTHONPATH=src uv run --locked python benchmarks/answer_eval.py --output /tmp/answers.json
```
