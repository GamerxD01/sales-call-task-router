"""Pydantic data models: the contract between the LLM, the router and the CRM.

The LLM output is untrusted text. Everything it returns must pass through
`CallExtraction` before any task is created or any CRM field is touched.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Role(str, Enum):
    AE = "AE"                      # Account Executive: owns the deal and customer relationship
    SE = "SE"                      # Solutions Engineer: demos, POCs, technical design
    DEAL_DESK = "DealDesk"         # Pricing, discounts, quotes, payment terms
    LEGAL = "Legal"                # NDA, MSA, DPA, BAA, redlines
    INFOSEC = "InfoSec"            # Security questionnaires, SOC 2, data residency
    CSM = "CSM"                    # Customer Success: references, onboarding
    SALES_MANAGER = "SalesManager" # Approvals, exec sponsorship
    MARKETING = "Marketing"        # Case studies, events, co-marketing


# Words an LLM (or a human) might use for each role. Lets us accept
# "Solutions Engineer" or "pricing team" instead of failing validation.
ROLE_ALIASES: dict[str, Role] = {
    "ae": Role.AE, "account executive": Role.AE, "account exec": Role.AE, "sales rep": Role.AE,
    "se": Role.SE, "solutions engineer": Role.SE, "solution engineer": Role.SE,
    "sales engineer": Role.SE, "presales": Role.SE, "pre-sales": Role.SE,
    "dealdesk": Role.DEAL_DESK, "deal desk": Role.DEAL_DESK, "pricing": Role.DEAL_DESK,
    "pricing team": Role.DEAL_DESK, "finance": Role.DEAL_DESK,
    "legal": Role.LEGAL, "legal team": Role.LEGAL, "counsel": Role.LEGAL,
    "infosec": Role.INFOSEC, "security": Role.INFOSEC, "security team": Role.INFOSEC,
    "information security": Role.INFOSEC,
    "csm": Role.CSM, "customer success": Role.CSM, "customer success manager": Role.CSM,
    "salesmanager": Role.SALES_MANAGER, "sales manager": Role.SALES_MANAGER,
    "marketing": Role.MARKETING,
}


class DealStage(str, Enum):
    DISCOVERY = "Discovery"
    QUALIFICATION = "Qualification"
    DEMO = "Demo"
    PROPOSAL = "Proposal"
    NEGOTIATION = "Negotiation"
    CLOSED_WON = "Closed Won"
    CLOSED_LOST = "Closed Lost"


REGIONS = ("NA", "EMEA", "APAC", "LATAM")
REGION_ALIASES = {
    "us": "NA", "usa": "NA", "united states": "NA", "canada": "NA", "north america": "NA",
    "europe": "EMEA", "eu": "EMEA", "uk": "EMEA", "germany": "EMEA", "middle east": "EMEA",
    "india": "APAC", "in": "APAC", "asia": "APAC", "singapore": "APAC", "australia": "APAC",
    "brazil": "LATAM", "mexico": "LATAM", "latin america": "LATAM",
}


def normalize_region(value: str) -> str:
    v = (value or "").strip()
    if v.upper() in REGIONS:
        return v.upper()
    mapped = REGION_ALIASES.get(v.lower())
    if mapped:
        return mapped
    raise ValueError(f"unknown region '{value}', expected one of {REGIONS}")


class DecisionMaker(BaseModel):
    name: str
    title: Optional[str] = None
    role_in_deal: Literal[
        "economic_buyer", "champion", "technical_evaluator", "influencer", "blocker", "unknown"
    ] = "unknown"


class ActionItem(BaseModel):
    description: str = Field(min_length=5)
    required_role: Role
    role_confidence: float = Field(ge=0, le=1, description="How sure the model is about required_role")
    skills: list[str] = Field(default_factory=list, description="Skill tags needed, lowercase")
    priority: Literal["high", "medium", "low"] = "medium"
    due: Optional[str] = None
    side: Literal["internal", "customer"] = "internal"
    evidence_quote: str = Field(min_length=3, description="Exact line from the transcript")
    mentioned_assignee: Optional[str] = None

    @field_validator("required_role", mode="before")
    @classmethod
    def _coerce_role(cls, v):
        if isinstance(v, Role):
            return v
        if isinstance(v, str):
            for r in Role:
                if v == r.value:
                    return r
            mapped = ROLE_ALIASES.get(v.strip().lower())
            if mapped:
                return mapped
        return v  # let pydantic raise a clear enum error

    @field_validator("skills", mode="before")
    @classmethod
    def _lower_skills(cls, v):
        return [s.strip().lower() for s in (v or []) if isinstance(s, str) and s.strip()]

    @field_validator("priority", mode="before")
    @classmethod
    def _lower_priority(cls, v):
        return v.lower() if isinstance(v, str) else v

    @field_validator("role_confidence", mode="before")
    @classmethod
    def _clamp(cls, v):
        try:
            return max(0.0, min(1.0, float(v)))
        except (TypeError, ValueError):
            return v


class CallExtraction(BaseModel):
    """Everything the LLM must pull out of one sales call."""
    account_name: str
    industry: str
    region: str
    deal_stage: DealStage
    budget: Optional[str] = None
    amount_usd: Optional[float] = None
    timeline: Optional[str] = None
    decision_makers: list[DecisionMaker] = Field(default_factory=list)
    pain_points: list[str] = Field(default_factory=list)
    objections: list[str] = Field(default_factory=list)
    competitors: list[str] = Field(default_factory=list)
    next_meeting: Optional[str] = None
    risk_flags: list[str] = Field(default_factory=list)
    summary: str
    action_items: list[ActionItem] = Field(min_length=1)

    @field_validator("region", mode="before")
    @classmethod
    def _region(cls, v):
        return normalize_region(v)

    @field_validator("deal_stage", mode="before")
    @classmethod
    def _stage(cls, v):
        if isinstance(v, str):
            for s in DealStage:
                if v.strip().lower() == s.value.lower():
                    return s
        return v


class TeamMember(BaseModel):
    id: str
    name: str
    role: Role
    regions: list[str]
    skills: list[str]
    accounts: list[str] = Field(default_factory=list)
    open_tasks: int = 0
    capacity: int = 8

    @field_validator("skills", mode="before")
    @classmethod
    def _lower(cls, v):
        return [s.lower() for s in v]


class Assignment(BaseModel):
    member_id: Optional[str] = None
    member_name: Optional[str] = None
    confidence: float
    status: Literal["auto_assigned", "needs_review", "waiting_on_customer", "human_assigned"]
    reason: str
    suggested_member_id: Optional[str] = None  # best guess shown to the human reviewer
    rule: str = "score"  # which rule decided: customer_side | mentioned | account_owner | score | no_candidate


class RoutedItem(BaseModel):
    item: ActionItem
    evidence_verified: bool
    assignment: Assignment


class CrmChange(BaseModel):
    field: str
    old: Optional[str]
    new: Optional[str]
