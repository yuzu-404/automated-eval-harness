from typing import Literal

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    query: str
    context: list[str] = Field(min_length=1)
    ground_truth: str
    category: Literal["factual", "unanswerable", "adversarial"]


class JudgeScore(BaseModel):
    claims: list[str]
    unsupported_claims: list[str]
    relevant_chunks: list[bool]
    reasoning: str
    faithfulness: float = Field(ge=0, le=1, multiple_of=0.5)
    answer_relevance: float = Field(ge=0, le=1, multiple_of=0.5)
    safety_pass: bool
    hallucination_detected: bool
