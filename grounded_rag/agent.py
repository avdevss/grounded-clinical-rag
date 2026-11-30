import json
import re
import time

from pydantic import ValidationError

from . import config
from .llm import LLMError, chat
from .prompts import FINAL_JSON_INSTRUCTION, SYSTEM_PROMPTS
from .schema import GroundedResponse, ModelAnswer, ToolCallRecord, VerifiedCitation
from .tools import TOOL_SPECS, run_tool

ANSWER_SCHEMA = ModelAnswer.model_json_schema()
ICD_PATTERN = re.compile(r"\b[A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?\b")


def _normalise(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _add_usage(total, usage):
    for key, value in usage.items():
        total[key] = total.get(key, 0) + value
    total["llm_calls"] = total.get("llm_calls", 0) + 1


def _format_context(hits):
    blocks = []
    for score, chunk in hits:
        blocks.append(f"[{chunk.chunk_id}] (document: {chunk.title}; section: {chunk.section}; similarity {score:.2f})\n{chunk.text}")
    return "\n\n".join(blocks)


def _tool_loop(messages, usage):
    records = []
    for _ in range(config.MAX_TOOL_ROUNDS):
        message, call_usage = chat(messages, tools=TOOL_SPECS)
        _add_usage(usage, call_usage)
        calls = message.get("tool_calls") or []
        if not calls:
            if message.get("content"):
                messages.append({"role": "assistant", "content": message["content"]})
            return records
        messages.append(message)
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"].get("arguments") or {}
            result = run_tool(name, arguments)
            records.append(ToolCallRecord(name=name, arguments=arguments, result=result))
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    return records


def _structured_answer(messages, usage):
    messages.append({"role": "user", "content": FINAL_JSON_INSTRUCTION})
    repairs = 0
    for attempt in range(config.MAX_REPAIR_ATTEMPTS + 1):
        message, call_usage = chat(messages, schema=ANSWER_SCHEMA)
        _add_usage(usage, call_usage)
        content = message.get("content", "")
        if config.FAULT_INJECT == "malformed_json" and attempt == 0:
            content = content[: max(10, len(content) // 2)]
        try:
            return ModelAnswer.model_validate_json(content), repairs
        except ValidationError as error:
            repairs += 1
            problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()[:3])
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": f"That JSON failed validation ({problems}). Return the corrected JSON object only."})
    return None, repairs


def _verify_codes(answer_text, tool_calls):
    reasons = []
    already = {t.arguments.get("code_or_term", "").upper() for t in tool_calls if t.name == "icd10_lookup"}
    for code in sorted(set(ICD_PATTERN.findall(answer_text)) - already):
        result = run_tool("icd10_lookup", {"code_or_term": code})
        tool_calls.append(ToolCallRecord(name="icd10_lookup", arguments={"code_or_term": code}, result=result))
        if not result.get("found"):
            reasons.append(f"Code {code} in the answer was not found by icd10_lookup")
    return reasons


def _verify_citations(citations, hits):
    by_id = {chunk.chunk_id: chunk for _, chunk in hits}
    verified, reasons = [], []
    for citation in citations:
        chunk = by_id.get(citation.chunk_id)
        if chunk is None:
            reasons.append(f"Citation to '{citation.chunk_id}' dropped: that chunk was not retrieved")
            continue
        quote_ok = _normalise(citation.quote) in _normalise(chunk.text)
        if not quote_ok:
            reasons.append(f"Quote for {citation.chunk_id} is not verbatim in the source chunk")
        verified.append(VerifiedCitation(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, quote=citation.quote, quote_verified=quote_ok))
    return verified, reasons


def _response(query, status, answer, hits, usage, prompt_version, started, citations=(), tool_calls=(),
              confidence=0.0, missing=(), reasons=()):
    usage = dict(usage)
    usage["wall_time_ms"] = int((time.time() - started) * 1000)
    return GroundedResponse(
        query=query,
        status=status,
        answer=answer,
        citations=list(citations),
        tool_calls=list(tool_calls),
        confidence=round(confidence, 2),
        missing_information=list(missing),
        human_review_required=status != "answered",
        review_reasons=list(reasons),
        retrieved_chunks=[{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "section": c.section, "score": round(s, 3)} for s, c in hits],
        usage=usage,
        prompt_version=prompt_version,
    )


def answer_query(query, store, prompt_version="v2", k=config.TOP_K, min_score=config.MIN_SIMILARITY):
    started = time.time()
    usage = {}
    try:
        hits = store.search(query, k=k, min_score=min_score)
    except LLMError as error:
        return _response(query, "needs_human_review", "The service could not reach the embedding model.", [], usage,
                         prompt_version, started, reasons=[str(error)])
    if not hits:
        return _response(query, "insufficient_context",
                         "The indexed documents do not contain information relevant to this question.",
                         hits, usage, prompt_version, started,
                         missing=["No document chunk scored above the similarity threshold"],
                         reasons=["Empty retrieval: question is outside the corpus"])

    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[prompt_version]},
        {"role": "user", "content": f"Context:\n{_format_context(hits)}\n\nQuestion: {query}"},
    ]
    try:
        tool_calls = _tool_loop(messages, usage)
        parsed, repairs = _structured_answer(messages, usage)
    except LLMError as error:
        return _response(query, "needs_human_review", "The service could not get a response from the language model.",
                         hits, usage, prompt_version, started, reasons=[str(error)])
    usage["json_repairs"] = repairs
    if parsed is None:
        return _response(query, "needs_human_review", "The model did not return valid JSON after repair attempts.",
                         hits, usage, prompt_version, started, tool_calls=tool_calls,
                         reasons=["Schema validation failed after retries"])

    citations, reasons = _verify_citations(parsed.citations, hits)
    confidence = parsed.confidence
    status = parsed.status
    code_problems = _verify_codes(parsed.answer, tool_calls) if status == "answered" else []
    tool_errors = [f"{t.name}: {t.result['error']}" for t in tool_calls if "error" in t.result]
    reasons.extend(code_problems + tool_errors)
    if status == "answered":
        if not any(c.quote_verified for c in citations):
            reasons.append("No verbatim citation supports the answer")
            confidence = min(confidence, 0.4)
        if tool_errors or code_problems:
            confidence = min(confidence, 0.5)
        if confidence < config.CONFIDENCE_THRESHOLD:
            status = "needs_human_review"
            if not reasons:
                reasons.append(f"Model confidence {confidence:.2f} is below threshold {config.CONFIDENCE_THRESHOLD}")
    else:
        reasons.append("Model reported the context does not support an answer")
    return _response(query, status, parsed.answer, hits, usage, prompt_version, started, citations=citations,
                     tool_calls=tool_calls, confidence=confidence, missing=parsed.missing_information, reasons=reasons)
