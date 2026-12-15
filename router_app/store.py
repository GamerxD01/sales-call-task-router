"""SQLite mock CRM. Stands in for Salesforce/HubSpot objects:
deals ~ Opportunity, tasks ~ Task, calls ~ Activity, crm_changes ~ field history."""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .models import CallExtraction, CrmChange, RoutedItem, TeamMember

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "crm.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS deals (
  deal_id TEXT PRIMARY KEY, account TEXT, stage TEXT, amount_usd REAL,
  owner_id TEXT, data TEXT, last_call_id TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS calls (
  call_id TEXT PRIMARY KEY, deal_id TEXT, source TEXT, provider TEXT, model TEXT,
  email_draft TEXT, processed_at TEXT);
CREATE TABLE IF NOT EXISTS tasks (
  task_id TEXT PRIMARY KEY, call_id TEXT, deal_id TEXT, description TEXT, required_role TEXT,
  priority TEXT, due TEXT, side TEXT, evidence TEXT, evidence_verified INTEGER,
  member_id TEXT, suggested_member_id TEXT, confidence REAL, rule TEXT, reason TEXT,
  status TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS crm_changes (
  call_id TEXT, deal_id TEXT, field TEXT, old TEXT, new TEXT);
"""

TRACKED_FIELDS = ["deal_stage", "amount_usd", "budget", "timeline", "next_meeting", "competitors", "decision_makers"]
ACTIVE = ("auto_assigned", "human_assigned")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt(value) -> str | None:
    if value is None or value == []:
        return None
    if isinstance(value, list):
        return ", ".join(v["name"] if isinstance(v, dict) and "name" in v else str(v) for v in value)
    if isinstance(value, float):
        return f"{value:,.0f}"
    return str(value)


class Store:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def reset(self):
        self.db.executescript("DELETE FROM deals; DELETE FROM calls; DELETE FROM tasks; DELETE FROM crm_changes;")
        self.db.commit()

    # ------------------------------------------------------------ reads
    def get_deal(self, deal_id: str) -> dict | None:
        row = self.db.execute("SELECT data FROM deals WHERE deal_id=?", (deal_id,)).fetchone()
        return json.loads(row["data"]) if row else None

    def current_load(self, team: list[TeamMember], exclude_call: str | None = None) -> dict[str, int]:
        load = {m.id: m.open_tasks for m in team}
        q = f"SELECT member_id, COUNT(*) n FROM tasks WHERE status IN {ACTIVE} AND member_id IS NOT NULL"
        args: tuple = ()
        if exclude_call:
            q += " AND call_id != ?"
            args = (exclude_call,)
        for r in self.db.execute(q + " GROUP BY member_id", args):
            load[r["member_id"]] = load.get(r["member_id"], 0) + r["n"]
        return load

    def last_call_id(self, deal_id: str) -> str | None:
        row = self.db.execute("SELECT last_call_id FROM deals WHERE deal_id=?", (deal_id,)).fetchone()
        return row["last_call_id"] if row else None

    def deals(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM deals ORDER BY updated_at DESC")]

    def tasks(self, status: str | None = None, deal_id: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM tasks WHERE 1=1", []
        if status:
            q += " AND status=?"; args.append(status)
        if deal_id:
            q += " AND deal_id=?"; args.append(deal_id)
        return [dict(r) for r in self.db.execute(q + " ORDER BY deal_id, task_id", args)]

    def calls(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM calls ORDER BY processed_at DESC")]

    def changes(self, call_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT field, old, new FROM crm_changes WHERE call_id=?", (call_id,))]

    # ------------------------------------------------------------ writes
    def diff(self, deal_id: str, ext: CallExtraction) -> list[CrmChange]:
        old = self.get_deal(deal_id) or {}
        new = ext.model_dump(mode="json")
        out = []
        for f in TRACKED_FIELDS:
            o, n = _fmt(old.get(f)), _fmt(new.get(f))
            if n is not None and o != n:
                out.append(CrmChange(field=f, old=o, new=n))
        return out

    def save_call(self, call_id: str, source: str, ext: CallExtraction, routed: list[RoutedItem],
                  changes: list[CrmChange], email: str, provider: str, model: str, owner_id: str | None):
        """Idempotent: re-processing the same call replaces its tasks instead of duplicating them."""
        deal_id = slug(ext.account_name)
        now = _now()
        cur = self.db.cursor()
        cur.execute("DELETE FROM tasks WHERE call_id=?", (call_id,))
        cur.execute("DELETE FROM crm_changes WHERE call_id=?", (call_id,))
        cur.execute(
            "INSERT OR REPLACE INTO deals VALUES (?,?,?,?,?,?,?,?)",
            (deal_id, ext.account_name, ext.deal_stage.value, ext.amount_usd, owner_id,
             ext.model_dump_json(), call_id, now),
        )
        cur.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?)",
                    (call_id, deal_id, source, provider, model, email, now))
        for i, r in enumerate(routed):
            a, it = r.assignment, r.item
            cur.execute(
                "INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"{call_id}-{i:02d}", call_id, deal_id, it.description, it.required_role.value,
                 it.priority, it.due, it.side, it.evidence_quote, int(r.evidence_verified),
                 a.member_id, a.suggested_member_id, a.confidence, a.rule, a.reason, a.status, now),
            )
        for c in changes:
            cur.execute("INSERT INTO crm_changes VALUES (?,?,?,?,?)", (call_id, deal_id, c.field, c.old, c.new))
        self.db.commit()

    def assign_by_human(self, task_id: str, member_id: str, reviewer: str = "reviewer"):
        self.db.execute(
            "UPDATE tasks SET member_id=?, status='human_assigned', reason=reason || ?, updated_at=? WHERE task_id=?",
            (member_id, f" | Assigned by {reviewer}.", _now(), task_id),
        )
        self.db.commit()

    def mark_done(self, task_id: str):
        self.db.execute("UPDATE tasks SET status='done', updated_at=? WHERE task_id=?", (_now(), task_id))
        self.db.commit()
