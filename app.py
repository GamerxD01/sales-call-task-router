"""Streamlit dashboard: streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from router_app.config import get_setting  # noqa: E402
from router_app.extractor import TRANSCRIPTS, ExtractionError  # noqa: E402
from router_app.llm import LLMClient  # noqa: E402
from router_app.pipeline import process_call  # noqa: E402
from router_app.router import load_rules, load_team  # noqa: E402
from router_app.store import Store  # noqa: E402

st.set_page_config(page_title="Sales Call -> Task Router", layout="wide")

STATUS_LABEL = {
    "auto_assigned": "Assigned",
    "human_assigned": "Assigned by reviewer",
    "needs_review": "Needs review",
    "waiting_on_customer": "Waiting on customer",
    "done": "Done",
}


# Each browser session gets its own in-memory mock CRM, so visitors of the public
# demo never see or wipe each other's data. (The CLI uses data/crm.db instead.)
if "store" not in st.session_state:
    st.session_state["store"] = Store(":memory:")
store = st.session_state["store"]
team = load_team()
rules = load_rules()
names = {m.id: m.name for m in team}
client = LLMClient()

# Public demo guardrails: protect the API quota.
MAX_TRANSCRIPT_CHARS = int(get_setting("MAX_TRANSCRIPT_CHARS", "15000"))
MAX_LIVE_RUNS = int(get_setting("MAX_LIVE_RUNS_PER_SESSION", "5"))
st.session_state.setdefault("live_runs", 0)


def live_runs_left() -> int:
    return max(0, MAX_LIVE_RUNS - st.session_state["live_runs"])


def run_call(text: str, source: str, want_offline: bool):
    """Process one call. Uses the live LLM only when a key exists and this session still
    has live runs left; otherwise falls back to offline mode."""
    use_offline = want_offline or not client.available or live_runs_left() == 0
    if not use_offline:
        st.session_state["live_runs"] += 1
    return process_call(text, store, client, source=source, team=team, rules=rules, offline=use_offline)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    offline = st.toggle("Offline mode (saved sample extractions)", value=not client.available,
                        disabled=not client.available,
                        help="Uses pre-saved extractions for the 3 sample calls. No API key needed.")
    if not client.available:
        st.caption("No API key configured: running in offline mode.")
    elif live_runs_left() == 0:
        st.caption(f":orange[Live LLM limit reached ({MAX_LIVE_RUNS} runs this session). Using offline mode.]")
    else:
        st.caption(f"LLM chain: {'offline fixtures' if offline else client.describe()}")
        st.caption(f"Live LLM runs left this session: {live_runs_left()} of {MAX_LIVE_RUNS}")
    st.caption(f"Auto-assign threshold: {rules.confidence_threshold}")
    if st.button("Process all 3 sample calls", width="stretch"):
        with st.spinner("Processing..."):
            for f in sorted(TRANSCRIPTS.glob("*.txt")):
                try:
                    run_call(f.read_text(encoding="utf-8"), f.name, offline)
                except ExtractionError as e:
                    st.error(f"{f.name}: {e}")
        st.success("Done: 3 calls processed. See the Task board and Review queue tabs.")
    if st.button("Reset mock CRM", width="stretch"):
        store.reset()
        st.session_state.pop("last", None)
        st.rerun()

st.title("Sales Call -> Task Router")
st.caption("Turns a sales call transcript into CRM updates, routed tasks and a follow-up email.")

tab_call, tab_board, tab_review, tab_pipe = st.tabs(
    ["Process a call", "Task board", "Review queue", "Pipeline (mock CRM)"])

# ------------------------------------------------------------------ process
with tab_call:
    samples = {f.name: f for f in sorted(TRANSCRIPTS.glob("*.txt"))}
    choice = st.selectbox("Sample transcript", list(samples) + ["(paste your own)"])
    default = samples[choice].read_text(encoding="utf-8") if choice in samples else ""
    text = st.text_area("Transcript", value=default, height=260, key=f"t_{choice}",
                        max_chars=MAX_TRANSCRIPT_CHARS,
                        help=f"Up to {MAX_TRANSCRIPT_CHARS:,} characters.")

    if st.button("Extract and route", type="primary", disabled=not text.strip()):
        if len(text) > MAX_TRANSCRIPT_CHARS:
            st.error(f"Transcript is too long ({len(text):,} characters). The limit is {MAX_TRANSCRIPT_CHARS:,}.")
        else:
            with st.spinner("Extracting deal data and action items..."):
                try:
                    st.session_state["last"] = run_call(
                        text, choice if choice in samples else "pasted", offline)
                except ExtractionError as e:
                    msg = str(e)
                    if live_runs_left() == 0 and client.available:
                        msg = (f"This session has used its {MAX_LIVE_RUNS} live LLM runs, so only the "
                               "3 bundled sample calls can be processed (offline mode).")
                    st.error(msg)

    res = st.session_state.get("last")
    if res:
        e = res.extraction
        st.divider()
        st.subheader(f"{e.account_name}")
        st.caption(f"Extracted by {res.provider} ({res.model}) | call id {res.call_id}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Stage", e.deal_stage.value)
        c2.metric("Region", e.region)
        c3.metric("Amount (USD)", f"${e.amount_usd:,.0f}" if e.amount_usd else ("see budget" if e.budget else "not stated"))
        c4.metric("Tasks (need review)",
                  f"{len(res.routed)} ({sum(r.assignment.status == 'needs_review' for r in res.routed)})")
        st.write(e.summary)

        left, right = st.columns(2)
        with left:
            st.markdown("**Budget:** " + (e.budget or "not stated"))
            st.markdown("**Timeline:** " + (e.timeline or "not stated"))
            st.markdown("**Next meeting:** " + (e.next_meeting or "not set"))
            st.markdown("**Decision makers**")
            for d in e.decision_makers:
                st.markdown(f"- {d.name}, {d.title or ''} ({d.role_in_deal.replace('_', ' ')})")
            st.markdown("**Competitors:** " + (", ".join(e.competitors) or "none mentioned"))
        with right:
            st.markdown("**Pain points**")
            for p in e.pain_points:
                st.markdown(f"- {p}")
            st.markdown("**Objections**")
            for o in e.objections:
                st.markdown(f"- {o}")
            if e.risk_flags:
                st.markdown("**Risks**")
                for r in e.risk_flags:
                    st.markdown(f"- :red[{r}]")

        st.markdown("#### Routed tasks")
        rows = []
        for r in res.routed:
            a = r.assignment
            owner = names.get(a.member_id) or (
                f"(suggested: {names.get(a.suggested_member_id)})" if a.suggested_member_id else "-")
            rows.append({
                "Status": STATUS_LABEL[a.status], "Task": r.item.description,
                "Role": r.item.required_role.value, "Owner": owner,
                "Confidence": a.confidence, "Priority": r.item.priority, "Due": r.item.due or "",
                "Why": a.reason, "Evidence": r.item.evidence_quote,
                "Evidence found": "yes" if r.evidence_verified else "NO",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config={"Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

        with st.container():
            st.markdown("#### CRM update")
            if res.changes:
                st.dataframe(pd.DataFrame([c.model_dump() for c in res.changes]).fillna("(empty)"),
                             width="stretch", hide_index=True,
                             column_config={"field": st.column_config.TextColumn(width="small"),
                                            "old": st.column_config.TextColumn(width="small"),
                                            "new": st.column_config.TextColumn(width="large")})
            else:
                st.caption("No field changes.")
        with st.container():
            st.markdown(f"#### Follow-up email draft ({res.email_source})")
            st.text_area("Email", res.email, height=360, label_visibility="collapsed")

# ------------------------------------------------------------------ board
with tab_board:
    tasks = store.tasks()
    if not tasks:
        st.info("No tasks yet. Process a call first.")
    else:
        load = store.current_load(team)
        cols = st.columns(4)
        for i, m in enumerate(team):
            mine = [t for t in tasks if t["member_id"] == m.id and t["status"] in ("auto_assigned", "human_assigned")]
            with cols[i % 4].container(border=True):
                st.markdown(f"**{m.name}**  \n{m.role.value} | {'/'.join(m.regions)}")
                st.progress(min(1.0, load[m.id] / m.capacity), text=f"Load {load[m.id]}/{m.capacity}")
                for t in mine:
                    st.markdown(f"**{t['description']}**  \n_{t['deal_id']}_ · confidence {t['confidence']:.2f}")
                    st.caption(t["reason"])
                if not mine:
                    st.caption("No new tasks from calls")
        waiting = [t for t in tasks if t["status"] == "waiting_on_customer"]
        if waiting:
            st.markdown("#### Waiting on customer")
            st.caption("Commitments the customer made on the call. Tracked so the AE can follow up.")
            st.dataframe(pd.DataFrame(waiting)[["deal_id", "description", "due"]].fillna(""),
                         width="stretch", hide_index=True)

# ------------------------------------------------------------------ review
with tab_review:
    queue = store.tasks(status="needs_review")
    deal_owner = {d["deal_id"]: d["owner_id"] for d in store.deals()}
    st.caption("Tasks below the confidence threshold, or with no valid owner, wait here for a human.")
    if not queue:
        st.success("Review queue is empty.")
    for t in queue:
        with st.container(border=True):
            st.markdown(f"**{t['description']}**  \n{t['deal_id']} | needs {t['required_role']} | "
                        f"confidence {t['confidence']:.2f}")
            st.caption(t["reason"])
            ids = [m.id for m in team]
            fallback = deal_owner.get(t["deal_id"])  # no suggestion: default to the deal's AE
            pick_id = t["suggested_member_id"] or fallback
            default_idx = ids.index(pick_id) if pick_id in ids else 0
            c1, c2 = st.columns([3, 1])
            pick = c1.selectbox("Assign to", ids, index=default_idx, key=f"sel_{t['task_id']}",
                                format_func=lambda i: f"{names[i]} ({next(m.role.value for m in team if m.id == i)})")
            if c2.button("Approve", key=f"ok_{t['task_id']}", width="stretch"):
                store.assign_by_human(t["task_id"], pick)
                st.rerun()

# ------------------------------------------------------------------ pipeline
with tab_pipe:
    deals = store.deals()
    if not deals:
        st.info("No deals yet.")
    else:
        df = pd.DataFrame(deals)[["account", "stage", "amount_usd", "owner_id", "updated_at"]]
        df["owner"] = df["owner_id"].map(names)
        st.dataframe(df.drop(columns=["owner_id"]), width="stretch", hide_index=True)
        st.markdown("#### Processed calls")
        st.dataframe(pd.DataFrame(store.calls())[["source", "deal_id", "provider", "model", "processed_at"]],
                     width="stretch", hide_index=True)
