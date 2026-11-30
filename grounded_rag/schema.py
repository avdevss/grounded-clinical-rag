from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str = Field(description="Identifier of a retrieved chunk, for example chart_note_001#3")
    quote: str = Field(min_length=1, max_length=400, description="Exact text copied from that chunk")


class ModelAnswer(BaseModel):
    status: Literal["answered", "insufficient_context"]
    answer: str = Field(description="Answer written only from the cited chunks, or a statement of what is missing")
    citations: list[Citation]
    confidence: float = Field(ge=0, le=1)
    missing_information: list[str] = Field(description="Facts needed to answer that the context does not contain")


class VerifiedCitation(Citation):
    doc_id: str
    quote_verified: bool


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict
    result: dict


class GroundedResponse(BaseModel):
    query: str
    status: Literal["answered", "insufficient_context", "needs_human_review"]
    answer: str
    citations: list[VerifiedCitation]
    tool_calls: list[ToolCallRecord]
    confidence: float = Field(ge=0, le=1)
    missing_information: list[str]
    human_review_required: bool
    review_reasons: list[str]
    retrieved_chunks: list[dict]
    usage: dict
    prompt_version: str
