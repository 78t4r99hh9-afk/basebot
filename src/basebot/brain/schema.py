"""What the brain may say. Structured output only; code validates everything."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Concern(BaseModel):
    model_config = ConfigDict(extra="forbid")
    severity: Severity
    text: str = Field(description="One or two sentences. What is wrong and the evidence.")


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(description="Dotted strategy.yaml key, e.g. 'exits.take_profit_pct'.")
    value_json: str = Field(description="New value as JSON, e.g. '12.0', '[\"trend_up\"]'.")


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    hypothesis: str = Field(description="A falsifiable statement the change tests.")
    changes: list[Change]
    rationale: str = Field(description="Which numbers in the context motivate this.")
    expected_effect: str = Field(description="Which metric should move, and by roughly how much.")
    overfitting_risk: str = Field(description="Why this might only fit noise in this sample.")


class NightlyReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(description="Plain-language state of the system in under 120 words.")
    observations: list[str]
    concerns: list[Concern]
    proposals: list[Proposal] = Field(description="At most three; none is a valid answer.")
    research_questions: list[str] = Field(description="Things to investigate that need new data.")
