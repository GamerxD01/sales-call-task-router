from pathlib import Path

from router_app.models import ActionItem, CallExtraction, TeamMember
from router_app.pipeline import process_call
from router_app.router import load_rules, load_team, route_all, route_item, skill_overlap
from router_app.store import Store

ROOT = Path(__file__).resolve().parent.parent
RULES = load_rules()


def member(id, role, regions=("NA",), skills=(), accounts=(), load=0, cap=6):
    return TeamMember(id=id, name=id.title() + " X", role=role, regions=list(regions),
                      skills=list(skills), accounts=list(accounts), open_tasks=load, capacity=cap)


def deal(region="NA", account="Acme", items=None):
    return CallExtraction(account_name=account, industry="SaaS", region=region, deal_stage="Demo",
                          summary="s", action_items=items or [item()])


def item(role="SE", skills=("poc",), side="internal", conf=0.9, named=None, priority="medium"):
    return ActionItem(description="do the thing", required_role=role, role_confidence=conf,
                      skills=list(skills), side=side, evidence_quote="do the thing",
                      mentioned_assignee=named, priority=priority)


def route(it, team, region="NA", account="Acme"):
    d = deal(region, account, [it])
    return route_item(it, d, team, RULES, {m.id: m.open_tasks for m in team})


def test_customer_side_items_are_tracked_not_assigned():
    a = route(item(side="customer"), [member("sam", "SE")])
    assert a.status == "waiting_on_customer" and a.member_id is None


def test_ae_task_goes_to_account_owner():
    team = [member("ann", "AE", accounts=["Acme"], load=7, cap=8), member("bob", "AE", load=0)]
    a = route(item(role="AE", skills=()), team)
    assert a.member_id == "ann" and a.rule == "account_owner"


def test_named_person_on_call_wins():
    team = [member("priya", "SE", skills=["poc"], load=5), member("dan", "SE", skills=["poc"], load=0)]
    a = route(item(named="Priya"), team)
    assert a.member_id == "priya" and a.rule == "mentioned"


def test_region_strict_role_without_coverage_goes_to_review():
    team = [member("hannah", "Legal", regions=["NA", "EMEA"], skills=["nda"])]
    a = route(item(role="Legal", skills=("nda",)), team, region="APAC")
    assert a.status == "needs_review" and "APAC" in a.reason


def test_missing_role_goes_to_review():
    a = route(item(role="Marketing", skills=("case study",)), [member("sam", "SE")])
    assert a.status == "needs_review" and a.rule == "no_candidate"


def test_best_skill_match_wins():
    team = [member("gen", "SE", skills=["kafka"]), member("sap", "SE", skills=["sap", "erp"])]
    a = route(item(skills=("sap", "erp")), team)
    assert a.member_id == "sap"


def test_workload_breaks_skill_tie():
    team = [member("busy", "SE", skills=["poc"], load=5), member("free", "SE", skills=["poc"], load=1)]
    a = route(item(), team)
    assert a.member_id == "free"


def test_overloaded_best_match_goes_to_review_with_suggestion():
    team = [member("dan", "SE", skills=["sap"], load=6, cap=6)]
    a = route(item(skills=("sap",)), team)
    assert a.status == "needs_review" and a.suggested_member_id == "dan"


def test_no_skill_match_and_low_role_confidence_goes_to_review():
    team = [member("sam", "SE", skills=["kafka"])]
    a = route(item(skills=("mainframe",), conf=0.6), team)
    assert a.status == "needs_review"


def test_load_is_updated_within_one_call():
    team = [member("a", "SE", skills=["poc"], load=2), member("b", "SE", skills=["poc"], load=2)]
    items = [item(), item(), item(), item()]
    routed = route_all(deal(items=items), "do the thing", team, RULES)
    owners = [r.assignment.member_id for r in routed]
    assert owners.count("a") == 2 and owners.count("b") == 2


def test_unverified_evidence_lowers_confidence():
    team = [member("sam", "SE", skills=["poc"])]
    d = deal(items=[item()])
    ok = route_all(d, "do the thing", team, RULES)[0]
    bad = route_all(d, "nothing like that was said", team, RULES)[0]
    assert ok.evidence_verified and not bad.evidence_verified
    assert bad.assignment.confidence < ok.assignment.confidence


def test_skill_overlap_partial_and_substring():
    assert skill_overlap(["sap", "poc"], ["sap s/4hana"]) == 0.5
    assert skill_overlap([], ["x"]) == 0.5


def test_pipeline_is_idempotent_and_sample_routing_is_stable():
    store = Store(":memory:")
    team = load_team()
    t = (ROOT / "data" / "transcripts" / "01_finvault_discovery.txt").read_text(encoding="utf-8")
    r1 = process_call(t, store, offline=True, team=team)
    r2 = process_call(t, store, offline=True, team=team)
    assert r1.call_id == r2.call_id
    assert len(store.tasks()) == len(r1.routed)  # no duplicates on re-run
    by_desc = {r.item.description: r.assignment for r in r2.routed}
    assert by_desc["Send the mutual NDA so Finvault can share test data"].status == "needs_review"
    poc = next(a for d, a in by_desc.items() if d.startswith("Build a POC plan"))
    assert poc.member_id == "priya"


def test_human_review_assignment():
    store = Store(":memory:")
    t = (ROOT / "data" / "transcripts" / "03_kraftwerk_negotiation.txt").read_text(encoding="utf-8")
    process_call(t, store, offline=True)
    review = store.tasks(status="needs_review")
    assert review
    store.assign_by_human(review[0]["task_id"], "lukas")
    assert store.tasks(status="human_assigned")[0]["member_id"] == "lukas"


def test_reprocessing_keeps_original_crm_diff():
    store = Store(":memory:")
    t = (ROOT / "data" / "transcripts" / "02_medaxis_proposal.txt").read_text(encoding="utf-8")
    r1 = process_call(t, store, offline=True)
    r2 = process_call(t, store, offline=True)
    assert r1.changes and [c.field for c in r2.changes] == [c.field for c in r1.changes]
