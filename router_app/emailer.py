"""Customer follow-up email. Uses the LLM when available; falls back to a template
so the pipeline never blocks on email drafting."""
from __future__ import annotations

from . import prompts
from .llm import LLMClient, LLMError
from .models import CallExtraction, RoutedItem


def template_email(ext: CallExtraction, routed: list[RoutedItem], ae_name: str) -> str:
    contact = ext.decision_makers[0].name.split()[0] if ext.decision_makers else "team"
    ours = [r.item for r in routed if r.item.side == "internal"]
    theirs = [r.item for r in routed if r.item.side == "customer"]

    def line(i):
        return f"- {i.description}" + (f" ({i.due})" if i.due else "")

    parts = [
        f"Subject: {ext.account_name} - recap and next steps",
        "",
        f"Hi {contact},",
        "",
        "Thank you for the time today. Here is what we heard:",
        *[f"- {p}" for p in ext.pain_points[:3]],
        "",
        "Next steps from our side:",
        *[line(i) for i in ours],
    ]
    if theirs:
        parts += ["", "What we agreed you would share:", *[line(i) for i in theirs]]
    if ext.next_meeting:
        parts += ["", f"Proposed next meeting: {ext.next_meeting}. Does that still work for you?"]
    parts += ["", "Best regards,", ae_name]
    return "\n".join(parts)


def draft_email(ext: CallExtraction, routed: list[RoutedItem], ae_name: str, client: LLMClient | None) -> tuple[str, str]:
    """Returns (email_text, source) where source is the provider name or 'template'."""
    if client and client.available:
        try:
            resp = client.complete(prompts.EMAIL_SYSTEM,
                                   prompts.email_user_prompt(ext.model_dump_json(), ae_name),
                                   json_mode=False, temperature=0.3)
            text = resp.text.strip()
            if text:
                return text, resp.provider
        except LLMError:
            pass
    return template_email(ext, routed, ae_name), "template"
