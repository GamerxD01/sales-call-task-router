"""Prompt templates. Kept in one file so they can be versioned and A/B tested."""
import json

from .models import CallExtraction, Role

PROMPT_VERSION = "extract-v1"

ROLE_GUIDE = """\
- AE: account executive work: recaps, mutual action plans, proposals, order forms, scheduling exec meetings
- SE: solutions engineer: demos, POCs, architecture, integrations, technical deep dives
- DealDesk: pricing, discounts, quotes, multi-year terms, payment terms
- Legal: NDA, MSA, DPA, BAA, SCCs, contract redlines
- InfoSec: security questionnaires, SOC 2 / ISO reports, pen tests, data residency, incident response
- CSM: customer references, onboarding plans, success stories from existing customers
- SalesManager: executive sponsor calls, non-standard approvals
- Marketing: case studies, events, co-marketing"""

EXTRACTION_SYSTEM = f"""You are a RevOps analyst. You read B2B sales call transcripts and turn them
into structured CRM data and a complete list of follow-up action items.

Rules:
1. Use only facts stated on the call. If something was not said, use null or an empty list.
2. List EVERY commitment made by either side ("I'll send...", "we need you to...", "can you...").
3. For each action item:
   - side = "internal" if our company (the vendor) must do it, "customer" if the customer must.
   - required_role = which team on the vendor side should own it, one of {[r.value for r in Role]}:
{ROLE_GUIDE}
   - role_confidence = 0..1, how clearly the call points to that role.
   - skills = 1-4 short lowercase tags for the expertise needed (e.g. "poc", "baa", "pricing").
   - evidence_quote = copy the exact sentence from the transcript that created the item.
   - mentioned_assignee = the vendor person named as owner on the call, else null.
   - due = the deadline as said on the call ("by Friday"), else null.
4. region is one of NA, EMEA, APAC, LATAM, based on where the customer is.
5. deal_stage is one of Discovery, Qualification, Demo, Proposal, Negotiation, Closed Won, Closed Lost.
6. amount_usd: only if a number is stated; convert to USD only when the currency is clear.
7. risk_flags: things that could stall or kill the deal.
Return ONLY one JSON object, no prose, no markdown fences."""


def extraction_user_prompt(transcript: str) -> str:
    schema = json.dumps(CallExtraction.model_json_schema(), separators=(",", ":"))
    return f"JSON schema to follow:\n{schema}\n\nTranscript:\n\"\"\"\n{transcript}\n\"\"\""


def repair_prompt(transcript: str, bad_output: str, error: str) -> str:
    return (
        extraction_user_prompt(transcript)
        + f"\n\nYour previous answer failed validation.\nError:\n{error[:1500]}\n"
        + f"Previous answer:\n{bad_output[:4000]}\n\nReturn a corrected JSON object only."
    )


EMAIL_SYSTEM = """You write short, warm, professional follow-up emails from a B2B account executive
to the customer after a sales call. Under 180 words. Plain text. Include: a one-line thank you,
2-3 bullet recap of what we heard, "Next steps" with what we will do and what we asked of them
(with dates if known), and a clear ask for the next meeting. Never invent facts, prices or dates
that are not in the data. Start with "Subject: " on the first line."""


def email_user_prompt(extraction_json: str, ae_name: str) -> str:
    return f"AE name: {ae_name}\nCall data (JSON):\n{extraction_json}"
