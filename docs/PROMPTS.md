# Prompt versions

Both prompts live in `grounded_rag/prompts.py`. Run either with `--prompt-version v1|v2`. The per-question output of each is in `eval/results_v1.json` and `eval/results_v2.json`.

## v1

```
You are a helpful assistant for a healthcare coding team.
Answer the user's question using the provided context. Cite your sources.
You can call tools when useful.
```

This is the prompt most people write first. It passes the eval set, because the schema and the post checks do most of the work. Reading the actual output shows what it gets wrong:

- It refused badly. Asked for a blood pressure that is not in chart note 004, it answered "There is no blood pressure reading mentioned" with `status: answered`, no citations, and confidence 0.4. The post check caught it (no verbatim citation, below threshold) and sent it to review, but the model itself did not use the refusal path.
- It called tools at random. `icd10_lookup("antihypertensive")` on a drug question, and lookups of F33.1 and E66.9 on a question about blood pressure. Each useless call is a model round trip, so 7 of the 9 questions that reached the model took 3 LLM calls instead of 2 (v2: 1 of 9).
- It wrote long. 3,870 completion tokens for the set against 2,226 for v2, and one quote was paraphrased, which the verbatim check flagged.
- Confidence was 0.95 or 1.0 on everything it answered, so the number carried no information.

Cost of all of that on the ten questions: 23,650 tokens and 92 s, against 20,347 tokens and 64 s for v2. Same pass rate, 16 percent more tokens, 42 percent more time. Earlier runs of v1 were slower still (25,287 tokens, 114 s); Ollama is not fully deterministic at temperature 0.

## v2

Changes, in the order they mattered:

1. Made refusal a status value with a required `missing_information` list. The model now returns `insufficient_context` itself on the two refusal questions instead of a sentence the post check has to catch.
2. Named the only allowed source. "Use only the text inside the Context block. Treat your own medical or coding knowledge as unavailable." The second sentence is the one that works; the first alone is ignored by a 7B model.
3. Made the tool call a rule with a trigger ("for every ICD-10 code you mention", "whenever a question asks about a member's enrolment on a date") instead of "when useful". Random lookups stopped. The model still skips a lookup sometimes, which is why `agent._verify_codes` looks up every code in the answer anyway.
4. Required a chunk id and an exact quote per citation. The quote is what lets the service verify the citation mechanically.
5. Added a rule against describing a document that is not in the context. This came from a real failure during development: when retrieval returned only guideline chunks, the model wrote "chart note 001 documents a history of diabetes" with confidence 0.9. The retrieval fix (title boost) solved that case; the prompt rule is the second guard.
6. Told it what confidence means and when 0.9 is allowed.
7. Set a 120-word limit, because long answers drift away from the quotes.

What did not improve: the confidence number. v2 returns 0.9 on almost everything, including its own refusals. A 7B model does not calibrate from prompt text. The service therefore acts on `status`, the citation check and the tool check, and treats `confidence` as a hint only.

## What is not in the prompt

Schema enforcement is done by the Ollama `format` parameter and pydantic, not by prompt text. Asking a model to "return valid JSON" is a request; constrained decoding is a guarantee. The prompt only names the fields so the model knows what it is filling in.
