# Grounded clinical document QA

A small service that answers questions about clinical notes and coding policy documents, and only from those documents. It retrieves the relevant chunks, lets the model call two tools (an ICD-10 lookup and a member eligibility check), and returns a JSON object that is validated against a schema. When the documents do not contain the answer, it says so instead of guessing.

Everything runs locally on Ollama. No API key, no data leaves the machine.

## Setup

```bash
brew install ollama
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Ollama must be running (`ollama serve` if it is not already).

## Run

```bash
.venv/bin/python -m grounded_rag chunks
.venv/bin/python -m grounded_rag query "What is the HbA1c of the patient in chart note 001 and which diabetes code was assigned?"
.venv/bin/python -m grounded_rag query "What is the capital of France?"
.venv/bin/python eval/run_eval.py
.venv/bin/python -m grounded_rag serve --port 8080
```

The `serve` command exposes `POST /query` with a body like `{"question": "..."}`.

Two fault switches exist for demos:

```bash
FAULT_INJECT=malformed_json .venv/bin/python -m grounded_rag query "..."
FAULT_INJECT=tool_timeout   .venv/bin/python -m grounded_rag query "..."
```

## How it works

```
question
   |
   v
hybrid retrieval (cosine on nomic embeddings + BM25 + title match) -> top 4 chunks above 0.50
   |                                   |
   | nothing above threshold           | chunks
   v                                   v
insufficient_context              LLM (qwen2.5:7b) with tool definitions
                                       |  <-> icd10_lookup / check_eligibility
                                       v
                                  LLM again with format = JSON schema
                                       |
                                  pydantic validation, up to 2 repair rounds
                                       |
                                  post checks: citations exist and are verbatim,
                                  every ICD-10 code in the answer is looked up,
                                  tool errors and low confidence flag human review
                                       |
                                       v
                                  GroundedResponse JSON
```

Files:

- `corpus/` nine synthetic documents: five chart notes, two internal coding guidelines, two payer policy excerpts. All names, identifiers and dates are made up.
- `grounded_rag/chunking.py` splits on markdown section headings, then by a 180-word window with 60 words of overlap if a section is longer than that. The corpus becomes 47 chunks.
- `grounded_rag/store.py` in-memory vector store. Embeddings are cached in `.cache/` so repeat runs are fast.
- `grounded_rag/tools.py` the two tools, run with a 2 second timeout.
- `grounded_rag/schema.py` the pydantic models. `ModelAnswer` is what the model must produce; `GroundedResponse` is what the service returns.
- `grounded_rag/prompts.py` system prompt v1 and v2. See `docs/PROMPTS.md` for what changed and why.
- `grounded_rag/agent.py` the loop described above.
- `eval/eval_set.json` and `eval/run_eval.py` ten questions with expected status, cited documents, keywords and tool use. Results land in `eval/results_v2.json` and `eval/results_v1.json`.
- `docs/NOTE.md` the architecture note, `docs/PROMPTS.md` the prompt comparison, `docs/TASK2.md` the written answers for Task 2.

## Chunking

Chart notes and policies already have a structure (HPI, Assessment, Plan; or policy sections). A section is the natural unit a coder would cite, and in this corpus every section fits in one chunk of 10 to 70 words. Longer sections fall back to a sliding window so a sentence cut at a boundary still appears whole in the next chunk. Chunk ids are `doc#n`, which is what the model cites.

Documents longer than the context window are not a problem for the retrieval path, because only the top chunks go into the prompt. For very long documents (a 200-page chart), the next step would be a two-level index: embed a short summary per document, pick documents first, then chunks within them.

## Output

Every response carries:

- `status`: `answered`, `insufficient_context`, or `needs_human_review`
- `citations[]`: chunk id, document id, the quoted text, and whether the quote was found verbatim in the chunk
- `tool_calls[]`: name, arguments and result of every tool call, including the ones the service ran itself to verify codes
- `confidence` from the model, capped by the post checks
- `missing_information[]` and `review_reasons[]`, which are the signals a reviewer acts on
- `usage`: tokens, model latency, number of LLM calls and JSON repairs

## Failure modes handled

| Failure | Where | What happens |
|---|---|---|
| Nothing relevant in the corpus | `agent.answer_query` | No LLM call. Returns `insufficient_context` with the reason. |
| Model answers from memory | prompt v2 plus citation check | Uncited or non-verbatim answers lose confidence and go to `needs_human_review`. |
| Malformed or invalid JSON | `agent._structured_answer` | Validation error is sent back to the model; two repair rounds, then `needs_human_review`. |
| Tool timeout or bad arguments | `tools.run_tool` | The error is returned as the tool result, recorded, and the answer is flagged. |
| Model server down, timeout, 429 or 5xx | `llm._post` | Two retries with backoff, then a `needs_human_review` response with the error. |
| Hallucinated ICD-10 code | `agent._verify_codes` | Every code in the answer is looked up; unknown codes flag review. |

## Eval

`python eval/run_eval.py` runs the ten questions and prints a pass or fail per question. Three of the ten are refusal cases: a fact that is absent from the named note, a general medical question the corpus does not cover, and an off-topic question.

Both prompts pass 10 of 10, because the schema and the post checks catch what the prompt misses. The difference is in how they get there: v1 refuses by accident (an uncited `answered` that the post check demotes), calls tools it does not need, and costs 16 percent more tokens and 42 percent more time. `docs/PROMPTS.md` has the detail, `eval/results_v1.json` and `eval/results_v2.json` the raw output.

## Where a human stays in the loop

This is a reading aid, not a coding engine. Before anything from it touches a patient chart or a payer submission:

- A certified coder reviews every suggested code. The service never adds a diagnosis the provider did not write, but a coder still has to confirm MEAT support and the date of service.
- Anything with `status != answered`, a non-verbatim citation, or a tool error goes to a review queue, not to a submission file.
- Provider queries stay with humans. The service can flag a condition without MEAT support; only a provider can change documentation.

## PHI

The corpus here is synthetic. Pointed at real charts, the service would need: a HIPAA-eligible model host under a BAA or, as here, inference inside the network; no raw note text in logs (log chunk ids and hashes, not content); encryption at rest for the index; role-based access to the endpoint; retention limits on queries and answers; and an audit trail of who asked what and what the model returned.

## Cost, latency, scale

Local: zero token cost. On a MacBook, one answered question takes 6 to 10 seconds for two model calls of about 2,000 prompt tokens and 300 completion tokens. The full ten-question eval runs in about a minute.

At thousands of documents a day the shape changes: embed in batches at ingest, move the index to pgvector or similar, run queries from a worker pool, and use a hosted small model for the extraction call. Rough hosted cost for 50,000 questions a month at this token profile is in `docs/TASK2.md`.

## Known limits

- Qwen 2.5 7B sometimes skips the tool call it was asked to make. The service compensates by looking up every code in the answer itself.
- Quote verification is a normalised substring match. A paraphrased quote is flagged, which is the safe direction, but it does produce some false flags.
- A 2-letter-plus-digit token such as `B12` matches the ICD-10 pattern and gets looked up; unknown codes only lower confidence, they do not block the answer.
- The eval checks status, citations, keywords and tool use. It does not grade answer quality beyond that.
