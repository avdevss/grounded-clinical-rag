# Task 1: architecture note

Madnoorkar Avanee Nagesh, mavanee23@iitk.ac.in

Repository: https://github.com/avdevss/grounded-clinical-rag

## What it is

A question-answering service over nine synthetic clinical documents: five chart notes, two internal coding guidelines (diabetes coding, MEAT criteria) and two payer policy excerpts (telehealth, eligibility). It answers only from those documents, cites the chunk it used, calls two tools, and returns schema-validated JSON. When the documents do not hold the answer, it says so. Everything runs locally on Ollama (Qwen 2.5 7B for chat, nomic-embed-text for embeddings), so nothing leaves the machine. Plain Python, pydantic as the only dependency.

## Architecture

1. Chunking. Documents split on markdown headings, because a chart note section (HPI, Assessment, Plan) or a policy section is the unit a coder would cite. A section longer than 180 words falls back to a sliding window with 60 words of overlap. The corpus becomes 47 chunks of 10 to 70 words with ids like `chart_note_001#3`. Long documents are fine on this path because only the top chunks enter the prompt; for a 200-page chart I would add a document level (summary per document, pick documents first, then chunks).

2. Retrieval. An in-memory hybrid index. Cosine similarity on embeddings carries 60 percent of the score, BM25 over the same chunks 40 percent, and a small boost goes to a chunk whose document title matches a numbered identifier in the question ("chart note 001"). Top 4 chunks above a combined score of 0.50 go into the prompt. If nothing clears the threshold the service returns `insufficient_context` without calling the model.

3. Tool round. The model gets the context, the question and two tool definitions: `icd10_lookup` (a 17-code table) and `check_eligibility` (a three-member enrolment table). Tool calls run with a 2 second timeout and the result, or the error, goes back to the model.

4. Structured answer. A second call with Ollama's `format` set to the pydantic JSON schema of `ModelAnswer`: status, answer, citations (chunk id plus exact quote), confidence, missing information. Pydantic validates the result; a validation error goes back to the model with the error text, up to two repair rounds.

5. Post checks in code, not in the prompt. Every cited chunk id must be in the retrieved set. Every quote must appear in its chunk after whitespace and punctuation normalisation. Every ICD-10 code in the answer text is looked up through the tool whether the model called it or not. A tool error, an unverified citation or confidence below 0.60 moves the status to `needs_human_review`.

## Prompt and reasoning design

Prompt v1 is three lines: be helpful, use the context, cite sources, call tools when useful. It passes the eval set, which surprised me until I read the output. It refused by accident (an uncited `answered` that the post check demoted), called `icd10_lookup` with "antihypertensive" as the argument, wrote long, and reported 0.95 confidence on everything.

Prompt v2 makes each of those a rule. Refusal is a status value with a required `missing_information` list, so the model refuses in structure rather than in prose. The only allowed source is named, and the sentence that works on a 7B model is "treat your own medical or coding knowledge as unavailable", not "use the context". Tool calls have triggers (every code mentioned, every enrolment question) instead of "when useful". Citations need a chunk id and an exact quote so the service can verify them. A rule forbids describing a document that is not in the context, which came from a real failure during development. Confidence is defined. Answers are capped at 120 words.

The result on the same ten questions: the same pass rate with 16 percent fewer tokens and 42 percent less time, clean refusals, and no stray tool calls. What did not improve is the confidence number: v2 says 0.9 on nearly everything, including its own refusals. The service therefore acts on status and the mechanical checks and treats confidence as a hint. `docs/PROMPTS.md` has the full comparison.

## Grounding and guardrails

Grounding is enforced three times: by retrieval (only retrieved text is in the prompt), by the prompt (rules 1, 3 and 5), and by the verifier (citation ids and verbatim quotes). The verifier is the one I trust; the prompt is advice, the quote check is a fact. Unsupported answers come back as `insufficient_context` (empty retrieval, or the model reports a gap) or `needs_human_review` (an answer exists but a check failed), both with `missing_information` and `review_reasons` so a reviewer sees why. Nothing other than `answered` would reach a submission file, and a certified coder would approve every suggested code even then. The service never adds a diagnosis the provider did not write.

Failure modes handled, each with a demo switch or an eval case: empty retrieval (q10, no model call), a fact absent from the named note (q08), a general medical question the corpus does not cover (q09), malformed JSON (`FAULT_INJECT=malformed_json` cuts the first response in half; the repair round fixes it, `json_repairs: 1`), a tool timeout (`FAULT_INJECT=tool_timeout`; the error is recorded and the status is a refusal with the member's enrolment listed as missing), model server down or 5xx (two retries, then `needs_human_review`), and a hallucinated ICD-10 code (looked up and flagged).

PHI: the corpus is synthetic. With real charts the service would need inference inside the network or under a BAA, no raw note text in logs (chunk ids and hashes only), encryption at rest for the index, access control on the endpoint, retention limits, and an audit trail.

## Evaluation results

Ten questions in `eval/eval_set.json`: seven answerable (two need `icd10_lookup`, one needs `check_eligibility`) and three refusals. Each case checks status, cited document, answer keywords, tool use, and that a refusal case did not get a confident answer.

| | v1 | v2 |
|---|---|---|
| Passed | 10 / 10 | 10 / 10 |
| Total tokens | 23,650 | 20,347 |
| Wall time | 92 s | 64 s |
| Questions with 3 model calls | 7 of 9 | 1 of 9 |
| Refusal q08 | `needs_human_review`, uncited, demoted by the post check | `insufficient_context` from the model |
| Stray tool calls | 3 | 0 |

A typical answered question costs about 2,000 prompt and 250 completion tokens over two model calls and takes 6 to 9 seconds on a MacBook. Hosted numbers for 50,000 documents a month are in the Task 2 answers.

## Known limitations

- Ten eval questions prove the plumbing, not the precision. A real eval needs a few hundred coder-reviewed cases. Model confidence is not calibrated in either prompt version.
- Qwen 2.5 7B skips a required tool call sometimes; `_verify_codes` compensates after the fact.
- Quote verification is a normalised substring match. A paraphrase is flagged, which is the safe direction, but it gives false flags (one per eval run).
- Retrieval is tuned on this corpus. The title boost and the 0.50 threshold would need re-tuning on real notes. The ICD-10 and eligibility tools are tables, not services.

## Productionizing inside RAAPID

Keep the shape, replace the parts. The index moves to pgvector or OpenSearch with embeddings computed at ingest. The model moves to a hosted tier under a BAA, or vLLM on an internal GPU node, with the structured-output and tool-call contract unchanged. The two tools become clients for the real ICD-10 and eligibility services, with a circuit breaker and a rate limiter in front of the model API. The eval becomes a few hundred de-identified, coder-adjudicated cases that run on every prompt or model change, with hallucination rate as the release gate. Every response already carries `prompt_version`, chunk ids, tool results and usage, so logging them gives the audit trail. The review queue, with a coder staffed on it, comes first: the flags only mean something if a human acts on them. Rollout starts with a week of shadow mode beside the coders.
