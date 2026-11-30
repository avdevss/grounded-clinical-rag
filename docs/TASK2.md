# Task 2: written answers

Madnoorkar Avanee Nagesh, mavanee23@iitk.ac.in

## Debug it

The piece under test is `_structured_answer` in `grounded_rag/agent.py`. It asks the model for the final JSON with `format` set to the pydantic schema, validates with `ModelAnswer.model_validate_json`, and on failure sends the bad text back with a "fix this" message, up to two times.

Production failure: a partial payload. The model hits its output limit or the connection drops, and the text ends at `"quote": "HbA1c 8.2`. Pydantic raises `json_invalid`, the repair loop sends the half-object back, and the model, with the same context plus the broken text, gets truncated again. After two rounds the service returns `needs_human_review`, so nothing bad leaks, but the question is lost and the retries cost three times the tokens. `FAULT_INJECT=malformed_json` reproduces it.

Detection: `usage.json_repairs` is on every response; a repair rate above a few percent is the alarm, and the pydantic error type says whether it is truncation (`json_invalid` at end of input) or a schema miss (`missing`, `literal_error`). Immediate fix: read `done_reason` from Ollama, and when it is `length`, do not ask the model to repair text it cannot finish; raise the output limit or drop the lowest-scoring chunk and retry once.

The design flaw: the repair loop assumes every validation failure is the model's mistake, so a budget or transport problem is treated as a prompt problem. Classify the failure first and give each kind its own path; only the schema miss goes back to the model. A second, quieter flaw: pydantic ignores unexpected fields by default, so a model that invents `confidence_reason` passes silently while a renamed field fails loudly. I would set `extra="forbid"` so schema drift is visible on day one.

## RAG vs long-context vs fine-tuning for HCC coding

They answer different questions. RAG for anything that changes or must be cited: coding guidelines, CMS HCC model versions (v24 to v28 moved codes between categories), payer policies like the telehealth rule in my corpus. A coder will not accept "the model knows" as support; the citation is the product, and a guideline update is a document reload, not a training run. Long context for the chart itself: MEAT support is spread across sections (lab in one, assessment in another, medications in a third) and chunk retrieval breaks those links. For a 20 to 60 page chart, put the whole chart in the prompt and keep RAG for the rules. Fine-tuning for a stable, high-volume classification with a fixed label space and tens of thousands of coder-adjudicated examples: the win is a smaller, cheaper first-pass model, not knowledge. Never fine-tune to teach guidelines; they change yearly and weights cannot be cited.

What moves the call: 10x volume makes the fine-tuned first pass worth its maintenance cost, with RAG kept for the rule check. An audit-grade accuracy bar means stacking all three with a human checkpoint on every submitted code. A new client with a few hundred charts leaves RAG plus long context on a frontier model as the only honest option; there is nothing to fine-tune on.

## Cost and latency estimate

Workflow: 50,000 chart summaries a month, about 2,000 context tokens each, one LLM call plus one tool call per document. Tier: Claude Sonnet 5.5 at list price, $2 per million input tokens and $10 per million output (November 2026).

Per document: 2,000 context plus about 600 tokens of system prompt, schema and tool definitions, so 2,600 input, and about 300 output. In a standard agent loop the tool call forces a second model turn (tool request, then answer with the result), which doubles the input. Realistic profile: 5,500 input and 350 output tokens per document. Monthly: 275M input and 17.5M output, about $725 a month on Sonnet 5.5, about $36 on Haiku 5.5, about $1,450 on Opus 5.5. Latency: 4 to 6 s per model turn, 8 to 12 s per document with the tool round trip; 5 to 7 days sequential, 6 to 8 hours with 20 workers. It is a batch workload.

Highest-leverage change: run the tool before the model, not inside the loop. The tool input is known from the document (the codes in the note, the member id, the date), so call it deterministically and put the result in the first prompt. That removes the second turn, halves input tokens and latency, and changes nothing about what the model sees when it answers. The Batch API at half price is the second lever with zero accuracy risk; a model downgrade is the third and the only one that needs an eval first.

## Failure-mode audit

Task 1 architecture: hybrid retrieval over an in-memory index, a model call with tool definitions, tool execution with a timeout, a second call with a JSON schema, pydantic validation with two repair rounds, then post checks (citation exists and is verbatim, every ICD-10 code resolves through the tool, no tool errors, confidence above 0.6). Anything that fails a check is `needs_human_review`.

1. Retrieval returns the wrong document and the model answers about it anyway. I hit this during development: a question about chart note 001 pulled only guideline chunks and the model described a note it had not seen. Control: a cited chunk must be in the retrieved set (unknown ids are dropped) plus the verbatim quote check. Upstream control for production: when the question names a document, fetch it by id instead of hoping the embedding catches it.
2. A tool is slow or down and the model fills the gap from memory. Control: a 2 second timeout with the error returned as the tool result, which the post check turns into a review flag and a confidence cap. In production add a circuit breaker so a dead dependency fails fast, and a rate limiter in front of the model API so 50,000 documents do not become a 429 storm.
3. A confident answer with no support. Prompt v1 did this: "There is no blood pressure reading" with `status: answered` and no citations. Control: the confidence threshold and the "no verbatim citation" rule send it to review, and the human checkpoint is the real control: nothing other than `answered` reaches a submission file, and a coder approves every code even then. Log chunk ids and tool results per response so the reviewer can see why the service said what it said.

## Evaluation approach

Exact match is the wrong frame, because two certified coders disagree on a share of charts. Build the gold set from double-coded charts with a third coder adjudicating; the inter-coder agreement rate is the ceiling, and a model that matches the adjudicated set as often as one coder matches the other is at human level.

Score at the code level with precision and recall and report them separately: a missed HCC is lost revenue, an unsupported HCC sent to a payer is a compliance risk, and the second is worse. Score at the evidence level too: for each suggested code, does the cited text contain MEAT support for that condition? That yes or no is the direct measure of hallucination; the verbatim quote check in my build is its automated proxy. Hallucination rate is the share of suggested codes whose quote is not in the chart or does not support the condition, measured on a held-out set on every prompt, model or retrieval change, graded by a model judge for a number on every run and spot checked against coders monthly so the judge does not drift. Track refusals as a first-class metric (refused when a coder also would, refused when a coder coded it), and run on the real distribution: short telehealth notes, OCR noise, the languages the client actually sends.

## Deployment call

As-is is not a good idea, and the reason is not the code. It is a Python process with an in-memory index, a 7B model on a laptop, nine synthetic documents and ten eval questions. First: a PHI boundary (inference inside the network or under a BAA, no note text in logs, encryption at rest, retention policy); an eval set of a few hundred de-identified, coder-reviewed cases with a measured hallucination rate; and a review queue with a coder actually staffed on it, otherwise the human in the loop is a sentence in a README.

If the team needs it tomorrow, for internal use on de-identified data only: a container on an internal cluster or VM behind the VPN, the model on vLLM or Ollama on a GPU node in the same network, company SSO in front of the endpoint with a per-user token so every query has an owner. Logging: structured JSON per request (query hash, chunk ids, tool calls, status, confidence, tokens, latency) into the existing log stack, with alerts on the `needs_human_review` rate, the `json_repairs` rate and p95 latency. Rollback: the service is stateless apart from the embedding cache, so it is the previous container tag; corpus and prompts are versioned in git and every response carries `prompt_version`, so any answer traces to the prompt that produced it. Real users only after a week of shadow mode beside the coders, where nothing the service says reaches a submission.
