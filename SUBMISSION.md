# Sales Call → Task Router — Assignment Submission

**To:** Devansh Arora, Associate GTM, Techolution
**From:** Chandra Prakash, AI Full Stack Intern candidate

## Problem I picked
The one you raised in the L2 interview: after a sales call, the follow-up work is spread across many people (AE, solutions engineer, pricing, legal, security). How do we pull the information out of the call, turn it into tasks, give each task to the right person, and do this at 1000x for a large multinational?

## Gaps
- **Data-entry burden:** AEs retype calls into the CRM, and fields stay empty.
- **Dropped follow-ups:** "We'll send the SOC 2 report" never becomes a ticket.
- **Wrong owner:** tasks go to whoever the AE knows, not the right region, skill or someone with free capacity.
- **Slow handoffs:** Legal and Pricing hear about tasks days late, so board and fiscal-year deadlines slip.
- **Forecast inaccuracy:** stage, budget, timeline and buyers live in the AE's head.

## What I built
A working Python demo (Streamlit dashboard + CLI):
1. **LLM extraction** of deal data (stage, budget, timeline, decision makers, pains, objections, competitors, risks) and every action item, as **Pydantic-validated JSON**. Each item must quote the exact transcript line, and quotes are checked against the transcript to catch invented tasks.
2. **Deterministic routing engine** (no LLM): customer-side items are tracked, not assigned → person named on the call → account owner for AE work → score on skills, workload and account familiarity, with region rules. Each assignment has a **confidence score and a plain-English reason**.
3. **Human review queue** for anything below 0.6 confidence, with a suggested owner.
4. **Mock CRM** (SQLite) with a field-level change diff, plus a **follow-up email draft**.
5. **Resilience:** no hard-coded model names. The best available model is picked automatically from each provider's live model list, with fallback across models and across providers (Gemini → Groq → NVIDIA Nemotron) and retries; a repair pass on invalid JSON; offline mode so the demo always runs; idempotent re-processing.

**Key design choice:** *the LLM extracts, rules route.* Understanding a conversation is fuzzy work for a model. Deciding ownership must be explainable, auditable and cheap at scale, so it lives in code and a per-tenant YAML config.

## Demo data
Three calls in different industries, regions and stages (fintech discovery in India, US hospital proposal, German manufacturing negotiation) and a seeded team of 8. They show the edge cases on purpose: no Legal person covers APAC, no CSM exists, and the best-fit SE is at capacity. All three go to review instead of being guessed.

## Scaling to 1000x (short)
Break the single pipeline into smaller stages (ingest → extract → route → CRM write/notify) connected by **queues**, with stateless autoscaling workers per stage. Add multi-tenant routing rules in config, region-local processing for data residency, `call_id`-based idempotency, retries with dead-letter queues, cost control (small model first, no LLM in routing, caching, per-tenant budgets), team-partitioned review queues whose overrides feed back into weights, and monitoring of latency, cost, override rate and schema failures. Details are in README section 7.

## Run it
```
pip install -r requirements.txt
cp .env.example .env      # add a Gemini / Groq / NVIDIA key (optional: offline mode works without one)
streamlit run app.py      # or: python cli.py --all
pytest -q                 # 43 tests
```

## Links
- Live demo: LIVE_DEMO_URL
- Demo video (3 min): https://github.com/GamerxD01/sales-call-task-router/blob/main/docs/demo.mp4
- Repository: https://github.com/GamerxD01/sales-call-task-router
- GitHub: https://github.com/GamerxD01
- LinkedIn: https://www.linkedin.com/in/chandra-prakash-27b08810c
