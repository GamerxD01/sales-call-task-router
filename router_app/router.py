"""Deterministic routing engine.

The LLM decides WHAT needs doing and WHICH ROLE should do it. This module decides
WHO, using hard rules first and a transparent score second. No LLM call here, so
routing is cheap, repeatable and easy to audit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .models import ActionItem, Assignment, CallExtraction, RoutedItem, TeamMember

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class RoutingRules:
    confidence_threshold: float
    weights: dict
    account_owner_roles: list
    region_strict_roles: list
    honour_named_assignee: bool
    penalties: dict


def load_rules(path: Path | None = None) -> RoutingRules:
    data = yaml.safe_load((path or ROOT / "config" / "routing_rules.yaml").read_text(encoding="utf-8"))
    return RoutingRules(**data)


def load_team(path: Path | None = None) -> list[TeamMember]:
    data = yaml.safe_load((path or ROOT / "config" / "team.yaml").read_text(encoding="utf-8"))
    return [TeamMember(**m) for m in data["members"]]


# ---------------------------------------------------------------- helpers

def _words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def evidence_in_transcript(quote: str, transcript: str) -> bool:
    """True if the quoted evidence really appears in the transcript (ignoring case,
    punctuation and whitespace). Catches hallucinated action items."""
    q, t = _words(quote), _words(transcript)
    if not q:
        return False
    if q in t:
        return True
    # Allow light paraphrase at the edges: check a solid 8-word window.
    tokens = q.split()
    if len(tokens) >= 8:
        for i in range(0, len(tokens) - 7):
            if " ".join(tokens[i:i + 8]) in t:
                return True
    return False


def skill_overlap(needed: list[str], has: list[str]) -> float:
    if not needed:
        return 0.5  # no skills requested: neutral
    hits = 0
    for n in needed:
        if any(n == h or n in h or h in n for h in has):
            hits += 1
    return hits / len(needed)


def _same_person(mentioned: str, member: TeamMember) -> bool:
    m = mentioned.strip().lower()
    full = member.name.lower()
    first = full.split()[0]
    return m == full or m == first or m == member.id


def _region_ok(member: TeamMember, region: str) -> bool:
    return region in member.regions


# ---------------------------------------------------------------- core

def route_item(
    item: ActionItem,
    deal: CallExtraction,
    team: list[TeamMember],
    rules: RoutingRules,
    load: dict[str, int],
    evidence_verified: bool = True,
) -> Assignment:
    """Pick an owner for one action item. `load` is mutated when a task is assigned,
    so later items in the same call see the updated workload."""
    P = rules.penalties
    evid = 1.0 if evidence_verified else P["unverified_evidence"]

    # Rule 0: things the customer promised are tracked, not assigned to our team.
    if item.side == "customer":
        return Assignment(
            confidence=1.0, status="waiting_on_customer", rule="customer_side",
            reason="Customer-side commitment; tracked so the AE can follow up.",
        )

    role = item.required_role
    candidates = [m for m in team if m.role == role]
    if not candidates:
        return Assignment(
            confidence=0.0, status="needs_review", rule="no_candidate",
            reason=f"No one on the team holds the {role.value} role. Pick an owner manually.",
        )
    if role.value in rules.region_strict_roles:
        in_region = [m for m in candidates if _region_ok(m, deal.region)]
        if not in_region:
            return Assignment(
                confidence=0.0, status="needs_review", rule="no_candidate",
                reason=f"No {role.value} covers region {deal.region} "
                       f"(available: {', '.join(m.name for m in candidates)}).",
            )
        candidates = in_region

    # Rule 1: a teammate named on the call keeps the task if they hold the role.
    if rules.honour_named_assignee and item.mentioned_assignee:
        for m in candidates:
            if _same_person(item.mentioned_assignee, m):
                conf = round(min(1.0, item.role_confidence * 0.95 * evid + 0.05), 2)
                return _assign(m, conf, rules, load, "mentioned",
                               f"{m.name} was named on the call for this task ({role.value}).")

    # Rule 2: AE work goes to the account owner.
    if role.value in rules.account_owner_roles:
        owners = [m for m in candidates if deal.account_name in m.accounts]
        if owners:
            m = owners[0]
            conf = round(item.role_confidence * 0.95 * evid + 0.05, 2)
            return _assign(m, min(conf, 1.0), rules, load, "account_owner",
                           f"{m.name} owns the {deal.account_name} account.")

    # Rule 3: score everyone who fits.
    w = rules.weights
    scored = []
    for m in candidates:
        cur = load.get(m.id, m.open_tasks)
        s_skill = skill_overlap(item.skills, m.skills)
        s_load = max(0.0, 1 - cur / m.capacity)
        s_fam = 1.0 if deal.account_name in m.accounts else 0.0
        if not _region_ok(m, deal.region):
            s_load *= 0.5  # out-of-region is possible but less attractive (time zones)
        score = w["skill"] * s_skill + w["load"] * s_load + w["familiarity"] * s_fam
        scored.append((score, s_skill, cur, m))
    scored.sort(key=lambda x: x[0], reverse=True)

    best_score, best_skill, best_load, best = scored[0]
    conf = item.role_confidence * (0.4 + 0.6 * best_score) * evid
    notes = []
    if item.skills and best_skill == 0:
        conf *= P["no_skill_match"]
        notes.append("no one has the requested skills")
    if best_load >= best.capacity:
        conf *= P["overloaded"]
        notes.append(f"{best.name} is at capacity ({best_load}/{best.capacity})")
    # A near-tie is only ambiguous when it trades skill against workload; two equally
    # skilled people with similar load are both fine picks.
    if len(scored) > 1 and best_score - scored[1][0] < 0.05 and abs(best_skill - scored[1][1]) > 0.2:
        conf *= P["tie"]
        notes.append(f"close call with {scored[1][3].name}")
    conf = round(min(conf, 1.0), 2)

    matched = [s for s in item.skills if any(s == h or s in h or h in s for h in best.skills)]
    reason = (
        f"{best.name} ({role.value}, {'/'.join(best.regions)}): "
        f"skills {', '.join(matched) or 'none matched'}; load {best_load}/{best.capacity}"
        + ("; knows the account" if deal.account_name in best.accounts else "")
        + (f". Flags: {'; '.join(notes)}" if notes else "")
    )

    if conf < rules.confidence_threshold:
        return Assignment(
            confidence=conf, status="needs_review", rule="score",
            suggested_member_id=best.id, member_name=None,
            reason=f"Low confidence. Suggested {reason}",
        )
    return _assign(best, conf, rules, load, "score", reason)


def _assign(m: TeamMember, conf: float, rules: RoutingRules, load: dict, rule: str, reason: str) -> Assignment:
    if conf < rules.confidence_threshold:
        return Assignment(confidence=conf, status="needs_review", rule=rule,
                          suggested_member_id=m.id, reason=f"Low confidence. Suggested: {reason}")
    load[m.id] = load.get(m.id, m.open_tasks) + 1
    return Assignment(member_id=m.id, member_name=m.name, confidence=conf,
                      status="auto_assigned", rule=rule, reason=reason)


def route_all(
    deal: CallExtraction,
    transcript: str,
    team: list[TeamMember],
    rules: RoutingRules,
    load: dict[str, int] | None = None,
) -> list[RoutedItem]:
    load = dict(load) if load else {m.id: m.open_tasks for m in team}
    # High-priority items pick owners first so they get the least-loaded people.
    order = {"high": 0, "medium": 1, "low": 2}
    indexed = sorted(enumerate(deal.action_items), key=lambda p: order[p[1].priority])
    results: dict[int, RoutedItem] = {}
    for idx, item in indexed:
        verified = evidence_in_transcript(item.evidence_quote, transcript)
        a = route_item(item, deal, team, rules, load, verified)
        results[idx] = RoutedItem(item=item, evidence_verified=verified, assignment=a)
    return [results[i] for i in range(len(deal.action_items))]
