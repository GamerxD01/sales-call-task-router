"""One sales call, end to end: extract -> route -> CRM diff -> email -> save.

At 1000x scale each step below becomes its own worker reading from a queue
(see README "How this scales to 1000x"). Keeping them as separate functions
here makes that split mechanical.
"""
from __future__ import annotations

from dataclasses import dataclass

from .emailer import draft_email
from .extractor import call_id_for, extract, normalize_transcript
from .llm import LLMClient
from .models import CallExtraction, CrmChange, RoutedItem, TeamMember
from .router import RoutingRules, load_rules, load_team, route_all
from .store import Store, slug


@dataclass
class CallResult:
    call_id: str
    deal_id: str
    extraction: CallExtraction
    routed: list[RoutedItem]
    changes: list[CrmChange]
    email: str
    email_source: str
    provider: str
    model: str
    notes: list


def account_owner(ext: CallExtraction, team: list[TeamMember]) -> TeamMember | None:
    for m in team:
        if m.role.value == "AE" and ext.account_name in m.accounts:
            return m
    for m in team:  # fall back to an AE covering the region
        if m.role.value == "AE" and ext.region in m.regions:
            return m
    return None


def process_call(
    transcript: str,
    store: Store,
    client: LLMClient | None = None,
    source: str = "pasted",
    team: list[TeamMember] | None = None,
    rules: RoutingRules | None = None,
    offline: bool = False,
) -> CallResult:
    team = team or load_team()
    rules = rules or load_rules()
    transcript = normalize_transcript(transcript)
    call_id = call_id_for(transcript)

    # 1. Extract (LLM or offline fixture), validated by Pydantic
    ext, meta = extract(transcript, client, offline=offline)

    # 2. Route with current workload (excluding this call, so re-runs don't double count)
    load = store.current_load(team, exclude_call=call_id)
    routed = route_all(ext, transcript, team, rules, load)

    # 3. CRM field diff against what we already knew about this account
    deal_id = slug(ext.account_name)
    if store.last_call_id(deal_id) == call_id:
        # Re-processing the same call: keep the diff it originally produced.
        changes = [CrmChange(**c) for c in store.changes(call_id)]
    else:
        changes = store.diff(deal_id, ext)

    # 4. Follow-up email
    owner = account_owner(ext, team)
    email, email_src = draft_email(ext, routed, owner.name if owner else "Account Team",
                                   None if offline else client)

    # 5. Persist (idempotent on call_id)
    store.save_call(call_id, source, ext, routed, changes, email, meta.provider, meta.model,
                    owner.id if owner else None)
    return CallResult(call_id, deal_id, ext, routed, changes, email, email_src,
                      meta.provider, meta.model, meta.notes)
