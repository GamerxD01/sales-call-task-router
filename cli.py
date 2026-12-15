"""Command-line runner.

  python cli.py --all                      # process the 3 bundled sample calls
  python cli.py data/transcripts/x.txt     # process one transcript
  python cli.py --all --offline            # no API key needed (saved sample extractions)
  python cli.py --all --save-fixtures      # refresh offline fixtures from the live LLM
  python cli.py --check                    # test each configured LLM provider
  python cli.py --reset                    # wipe the mock CRM
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from router_app.extractor import FIXTURES, TRANSCRIPTS  # noqa: E402
from router_app.llm import PROVIDERS, LLMClient  # noqa: E402
from router_app.pipeline import process_call  # noqa: E402
from router_app.router import load_team  # noqa: E402
from router_app.store import Store  # noqa: E402

ICON = {"auto_assigned": "OK  ", "needs_review": "REVW", "waiting_on_customer": "CUST", "human_assigned": "HUMN"}


def print_result(res, team_names):
    e = res.extraction
    print(f"\n=== {e.account_name} | {e.deal_stage.value} | {e.region} | via {res.provider} ({res.model})")
    print(f"    {e.summary}")
    if res.changes:
        print("  CRM updates:")
        for c in res.changes:
            print(f"    - {c.field}: {c.old or '(empty)'} -> {c.new}")
    print("  Tasks:")
    for r in res.routed:
        a = r.assignment
        who = team_names.get(a.member_id) or (f"suggest {team_names.get(a.suggested_member_id)}" if a.suggested_member_id else "-")
        ev = "" if r.evidence_verified else " [evidence NOT found in transcript]"
        print(f"    [{ICON[a.status]}] {r.item.required_role.value:<10} {a.confidence:.2f}  {who:<22} {r.item.description}{ev}")
        print(f"           why: {a.reason}")
    for n in res.notes:
        print(f"  note: {n}")


def main():
    ap = argparse.ArgumentParser(description="Sales Call -> Task Router")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--save-fixtures", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--email", action="store_true", help="print the follow-up email drafts")
    args = ap.parse_args()

    store = Store()
    if args.reset:
        store.reset()
        print("Mock CRM cleared.")
        if not (args.files or args.all):
            return

    if args.check:
        for p in PROVIDERS:
            c = LLMClient(providers=[p], max_retries=0)
            if not c.available:
                print(f"{p:<7} no key")
                continue
            from router_app.config import get_setting
            from router_app.model_select import candidates
            ranked, src = candidates(p, get_setting(PROVIDERS[p]["key_env"]), PROVIDERS[p].get("base_url"))
            print(f"{p:<7} models ({src}, best first): {', '.join(ranked[:5])}")
            try:
                r = c.complete("Reply with JSON only.", 'Return {"ok": true}')
                print(f"{p:<7} OK   using {r.model}: {r.text.strip()[:60]}")
            except Exception as ex:
                print(f"{p:<7} FAIL {str(ex)[:160]}")
        return

    client = None if args.offline else LLMClient()
    files = [Path(f) for f in args.files]
    if args.all:
        files = sorted(TRANSCRIPTS.glob("*.txt"))
    if not files:
        ap.print_help()
        return

    print(f"LLM: {'offline fixtures' if args.offline else client.describe()}")
    names = {m.id: m.name for m in load_team()}
    for f in files:
        res = process_call(f.read_text(encoding="utf-8"), store, client, source=f.name, offline=args.offline)
        print_result(res, names)
        if args.email:
            print(f"\n  --- email draft ({res.email_source}) ---\n{res.email}\n")
        if args.save_fixtures and res.provider != "offline-fixture":
            (FIXTURES / f"{f.stem}.json").write_text(
                json.dumps(res.extraction.model_dump(mode="json"), indent=2), encoding="utf-8")
            print(f"  saved fixture {f.stem}.json")


if __name__ == "__main__":
    main()
