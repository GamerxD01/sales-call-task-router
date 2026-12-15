# Sales Call → Task Router

**Live demo:** [LIVE_DEMO_URL](https://sales-call-task-router.streamlit.app/) · **[▶ Watch the full 3-minute demo](docs/demo.mp4)**

![Demo: process all calls, task board, review queue](docs/demo.gif)

An AI workflow that turns a B2B sales call transcript into:

1. **Structured deal data** for the CRM (stage, budget, timeline, decision makers, pain points, objections, competitors, risks)
2. **Every action item promised on the call**, each with the exact transcript line it came from
3. **An owner for each task** (AE, Solutions Engineer, Deal Desk, Legal, InfoSec, ...) based on role, skills, region, account ownership and current workload, with a confidence score and a plain-English reason
4. **A human review queue** for anything the system is not sure about
5. **A follow-up email draft** to the customer

Built as a take-home for Techolution (AI Full Stack Intern). It is a working demo, not production software.

---

## 1. The problem

After a sales call, the account executive (AE) usually leaves with 6 to 12 commitments, and most of them have to be delivered by other people: a security questionnaire (InfoSec), a revised quote (Deal Desk), contract redlines (Legal), a proof of concept (Solutions Engineer). Today the AE retypes the call into the CRM and pings people on Slack by hand.

In a large multinational company this happens thousands of times a week, across regions, product lines and teams.

## 2. Gaps this addresses

| Gap | What happens today | Cost |
|---|---|---|
| **Data-entry burden** | AEs spend hours a week writing CRM notes; fields stay empty | Less selling time, poor CRM data |
| **Dropped follow-ups** | "We'll send the SOC 2 report" never becomes a ticket | Lost trust, deal stalls |
| **Wrong owner** | Task goes to whoever the AE knows, not the right region, skill or someone with capacity | Rework, slow response, burnout |
| **Slow handoffs** | Legal or Pricing hears about the task days later | Longer sales cycle, missed deadlines (board dates, fiscal year ends) |
| **Forecast inaccuracy** | Stage, budget, timeline and buyers live only in the AE's head | Pipeline and forecast are guesses |
| **No accountability for the customer's side** | Customer promises (send data, bring the CFO) are forgotten | Deals stall with no one noticing |

## 3. The solution

**Core idea: the LLM extracts, deterministic rules route.**

- *Understanding a messy conversation* is the fuzzy part, so an LLM does it.
- *Deciding who owns a task* must be explainable, auditable, cheap and the same every time, so it is plain code driven by a config file. No LLM call is made for routing.

### Architecture

```mermaid
flowchart LR
  A[Call transcript<br/>txt / Zoom-Gong export] --> B[Ingest & normalize<br/>call_id = sha256]
  B --> C[LLM Extractor<br/>JSON schema prompt]
  C --> D{Pydantic valid?}
  D -- no --> E[Repair pass with error<br/>then fallback provider]
  E --> C
  D -- yes --> V[Evidence check<br/>quote must exist in transcript]
  V --> F[Routing Engine<br/>hard rules + scoring]
  G[(Team directory<br/>role, skills, region, load)] --> F
  H[routing_rules.yaml<br/>per-tenant config] --> F
  F -- confidence ≥ 0.6 --> I[Assigned tasks]
  F -- confidence < 0.6 --> J[Human review queue]
  D -- yes --> K[CRM updater<br/>field diff]
  D -- yes --> L[Follow-up email drafter]
  I & J & K & L --> M[(SQLite mock CRM)]
  M --> N[Streamlit dashboard]
```

### Components

| File | Job |
|---|---|
| `router_app/models.py` | Pydantic models: `CallExtraction`, `ActionItem`, `TeamMember`, `Assignment`. The contract the LLM must satisfy. |
| `router_app/llm.py` | REST client with retries, backoff and provider fallback: **Gemini → Groq → NVIDIA Nemotron** |
| `router_app/model_select.py` | **Automatic model selection**: reads each provider's live model list and picks the best available model |
| `router_app/prompts.py` | Versioned prompts for extraction, repair and email |
| `router_app/extractor.py` | Transcript → validated `CallExtraction`; robust JSON parsing; one repair pass; offline mode |
| `router_app/router.py` | Deterministic routing engine and evidence check |
| `router_app/store.py` | SQLite mock CRM (deals, calls, tasks, field-change history); idempotent writes |
| `router_app/emailer.py` | Follow-up email (LLM, with a template fallback) |
| `router_app/pipeline.py` | One call end to end |
| `app.py` | Streamlit dashboard (per-session store, live-run cap, transcript limit) |
| `router_app/config.py` | Reads settings from Streamlit secrets, then environment / `.env` |
| `cli.py` | Command-line runner |
| `config/team.yaml` | Seeded team of 8 |
| `config/routing_rules.yaml` | Thresholds, weights and rules (no code change needed to tune) |

### Data models (short)

- **Deal / CallExtraction**: account, industry, region, stage, budget, amount, timeline, decision makers (economic buyer / champion / technical evaluator / ...), pain points, objections, competitors, next meeting, risk flags, summary, action items
- **ActionItem**: description, required_role, role_confidence, skills, priority, due, side (internal / customer), evidence_quote, mentioned_assignee
- **TeamMember**: role, regions, skills, accounts owned, open tasks, capacity
- **Assignment**: owner, confidence, status (auto_assigned / needs_review / waiting_on_customer / human_assigned), rule used, reason, suggested owner

### Routing logic

For each action item, in priority order (high first, so urgent work gets the least-loaded people):

1. **Customer-side item** → not assigned; tracked as *waiting on customer* so the AE can chase it.
2. **Filter candidates** by required role. For region-strict roles (AE, Legal) the person must cover the deal's region. No candidate → review queue.
3. **Named on the call** ("Priya will send the POC plan") and holds the role → assign to them.
4. **AE work** → the account owner.
5. **Otherwise score** every candidate:
   `score = 0.5 × skill overlap + 0.3 × (1 − load / capacity) + 0.2 × knows the account`
6. **Confidence** = `role_confidence × (0.4 + 0.6 × score)`, multiplied by penalties for: nobody has the skills, best person is at capacity, an ambiguous skill-vs-load tie, or evidence not found in the transcript.
7. Confidence **< 0.6 → review queue** with a suggested owner; otherwise assign and increase that person's load, so the next task sees it.

Every assignment carries a reason, for example:
`Hannah Brooks (Legal, NA/EMEA): skills baa, hipaa, msa, redlines; load 5/8; knows the account`

### Automatic model selection

Model names change and get retired every few months, so none are hard-coded. On first use the app calls each provider's model-list API, filters out models that are not suitable (embedding, speech, safety/guard, vision-only), and ranks the rest:

| Provider | Ranking rule | Typical pick |
|---|---|---|
| Gemini | newest generation first, Flash before Pro before Flash-Lite, stable before preview; `*-latest` aliases first | newest Gemini Flash |
| Groq | largest chat model first (better extraction, still fast on Groq) | largest open model hosted |
| NVIDIA | Nemotron only; newest generation first, Super before Ultra before Nano | newest Nemotron Super |

The ranked list is cached for 6 hours. If a model fails because it is retired or doesn't support an option, the next ranked model is tried (up to 3 per provider). Auth or quota errors move on to the next provider. If the model list can't be fetched, a small built-in fallback list is used. To pin a model instead, set `GEMINI_MODEL`, `GROQ_MODEL` or `NVIDIA_MODEL` in `.env`; `auto` (the default) means automatic. `python cli.py --check` shows which models were found and which one is used.

### Guardrails against bad AI output

- **Schema validation**: anything that is not valid `CallExtraction` JSON is rejected, sent back once with the error ("repair pass"), then the next provider is tried.
- **Lenient where safe**: "Solutions Engineer" → `SE`, "India" → `APAC`, mixed-case stages and skills are normalized.
- **Evidence check**: every action item must quote the transcript. If the quote is not found, confidence drops and the UI flags it. This catches invented tasks.
- **Human in the loop**: low confidence never auto-assigns.
- **Idempotent**: the same transcript always gets the same `call_id`; re-processing replaces its tasks instead of duplicating them.

---

## Screenshots

| | |
|---|---|
| ![Sidebar and processing](docs/screenshots/01-sidebar-and-processing.png) | ![Routed tasks](docs/screenshots/02-routed-tasks.png) |
| **Sidebar and processing:** one click processes the 3 sample calls (offline mode, no key needed). | **Routed tasks:** every action item with its owner, confidence and reason. |
| ![CRM updates](docs/screenshots/03-crm-updates.png) | ![Task board](docs/screenshots/04-task-board.png) |
| **CRM updates:** the deal fields this call filled in or changed. | **Task board:** each person's tasks, workload, confidence and routing reason. |
| ![Review queue](docs/screenshots/05-review-queue.png) | ![Waiting on customer](docs/screenshots/06-waiting-on-customer.png) |
| **Review queue:** no APAC Legal for the NDA, SE at capacity for the SAP demo; a human picks the owner. | **Waiting on customer:** commitments the customer made, tracked for follow-up. |
| ![Follow-up email](docs/screenshots/07-follow-up-email.png) | |
| **Follow-up email:** a recap and next steps drafted from the call. | |

The video, GIF and screenshots are generated by `scripts/record_demo.py` (Playwright + ffmpeg).

## 4. How to run

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
# put at least one key in .env: GEMINI_API_KEY, GROQ_API_KEY or NVIDIA_API_KEY
```

**Dashboard**

```bash
streamlit run app.py
```
Click **Process all 3 sample calls** in the sidebar, or pick a transcript and press **Extract and route**. You can also paste any new transcript (needs an API key).

**CLI**

```bash
python cli.py --check                 # test each key and show which model was auto-selected
python cli.py --all --email           # run the 3 sample calls with the live LLM
python cli.py --all --offline         # no key needed
python cli.py path/to/transcript.txt
python cli.py --reset                 # clear the mock CRM
```

**Tests**

```bash
pytest -q
```
43 tests, all offline: the Streamlit app itself (via Streamlit's AppTest), the per-session live-run cap, automatic model ranking and fallback between models and providers, JSON parsing of messy model output (code fences, `<think>` blocks), validation failures, the repair pass, alias normalization, evidence checking, every routing rule, workload balancing, review-queue behaviour and idempotent re-processing.

**Deploy on Streamlit Community Cloud.** Keys are read from Streamlit secrets first, then environment variables / `.env`, so they never live in the repo. Copy the keys from `.streamlit/secrets.toml.example` into the app's **Settings → Secrets** box. Because the live app is public, it protects the API quota:
- each browser session gets its own in-memory mock CRM (visitors never see each other's data);
- a pasted transcript is limited to 15,000 characters;
- each browser session gets at most 5 live LLM runs, then falls back to offline mode;
- with no key configured the app runs fully in offline mode.

Limits can be changed with `MAX_LIVE_RUNS_PER_SESSION` and `MAX_TRANSCRIPT_CHARS` in Secrets.

**Offline mode.** If no API key is set, the app uses saved extractions in `data/fixtures/` for the 3 sample calls, so the demo always works. Routing, the CRM diff, the review queue and the template email still run live. These fixtures are reference outputs written to the same schema. Running `python cli.py --all --save-fixtures` with a key replaces them with real model output.

## 5. Sample data

Three calls for a fictional vendor, *StreamForge* (real-time data integration), each in a different industry, region and deal stage:

| Call | Industry | Region | Stage | What it shows |
|---|---|---|---|---|
| `01_finvault_discovery` | Fintech, Bengaluru | APAC | Discovery | Named SE gets the POC; RBI data residency goes to InfoSec; **NDA goes to review because no Legal person covers APAC** |
| `02_medaxis_proposal` | Hospital network, US | NA | Proposal | BAA/MSA to Legal, 3-year quote to Deal Desk, security questionnaire to InfoSec; **reference call goes to review because there is no CSM on the team** |
| `03_kraftwerk_negotiation` | Manufacturing, Germany | EMEA | Negotiation | Volume discount + Net 60 to Deal Desk, GDPR DPA to Legal; **SAP demo goes to review because the best-fit SE is at capacity** (after call 2 added to his load) |

The team (`config/team.yaml`): 3 AEs (APAC, NA, EMEA), 2 SEs, 1 Deal Desk, 1 Legal (NA/EMEA), 1 InfoSec (global).

## 6. Sample output

```
=== Finvault Payments | Discovery | APAC
  CRM updates:
    - deal_stage: (empty) -> Discovery
    - budget: (empty) -> Around INR 70 lakh set aside for data infrastructure this financial year
    - competitors: (empty) -> Confluent Cloud, Fivetran
    - decision_makers: (empty) -> Arjun Shah, Kavya Rao, Rajesh Menon
  Tasks:
    [OK  ] InfoSec  0.73  Rohan Kapoor   Send data residency and RBI compliance documentation, incl. SOC 2
           why: Rohan Kapoor (InfoSec): skills data residency, compliance, soc 2; load 3/6
    [REVW] Legal    0.00  -              Send the mutual NDA so Finvault can share test data
           why: No Legal covers region APAC (available: Hannah Brooks).
    [OK  ] SE       0.95  Priya Nair     Build a POC plan for the Postgres to Snowflake streaming pipeline
           why: Priya Nair was named on the call for this task (SE).
    [OK  ] AE       0.95  Aarav Mehta    Send call recap and mutual action plan
    [CUST] SE       1.00  -              Share anonymized sample dataset and schema docs
    [CUST] AE       1.00  -              Bring CFO Rajesh Menon to the next call

=== Kraftwerk Industrial | Negotiation | EMEA
    [OK  ] DealDesk 0.72  Meera Iyer     Get a volume discount for twelve plants and Net 60 terms approved
    [OK  ] Legal    0.71  Hannah Brooks  Send the GDPR DPA with standard contractual clauses
    [REVW] SE       0.38  suggest Daniel Demo the SAP S/4HANA connector in Kraftwerk's sandbox
           why: Low confidence. Suggested Daniel Ortiz: skills sap, erp, poc; load 6/6.
                Flags: Daniel Ortiz is at capacity (6/6)
    [REVW] Marketing 0.00 -              Explore a joint case study for Hannover Messe
```

---

## 7. How this scales to 1000x

The demo runs one call at a time in one process. For a large multinational (thousands of reps, tens of thousands of calls a week, many regions and business units) the same logic stays, but **the one pipeline is broken into smaller independent stages connected by queues**. Each stage scales, retries and fails on its own.

```mermaid
flowchart LR
  Z[Zoom / Gong / Teams<br/>webhooks] --> Q1[[calls.ingested]]
  Q1 --> W1[Transcribe + normalize<br/>workers]
  W1 --> Q2[[calls.transcribed]]
  Q2 --> W2[LLM extraction<br/>workers, rate-limited]
  W2 --> Q3[[calls.extracted]]
  Q3 --> W3[Routing workers<br/>no LLM, fast]
  Q3 --> W4[CRM writer<br/>Salesforce / HubSpot API]
  Q3 --> W5[Email drafter]
  W3 --> Q4[[tasks.routed]]
  Q4 --> W6[Task sync<br/>Jira / Slack / CRM tasks]
  Q4 --> R[Review queue UI]
  W2 -. failures .-> DLQ[(Dead-letter queue)]
```

**Break the pipeline into stages, joined by queues.**
Ingest, transcription, extraction, routing, CRM write-back and notifications become separate workers on a queue (Kafka, AWS SQS or Google Pub/Sub). Extraction is slow and expensive; routing takes milliseconds. Separate queues let each run at its own speed: a backlog of LLM calls never blocks routing, and a CRM outage never loses an extraction. In this repo, `pipeline.py` is already written as these separate steps, so the split is mechanical.

**Parallel workers with autoscaling.** Workers are stateless containers (Kubernetes or Cloud Run) that scale on queue depth. 1000x more calls means more workers, not a different design.

**Multi-tenant routing in config, not code.** Each business unit or country gets its own `routing_rules.yaml` and team directory, stored in a database and cached. Different thresholds, weights and region rules (e.g. "EU deals need EU Legal") can change without a deploy. The team directory syncs from the HRIS / CRM user table, and live workload comes from the task system.

**Regions and data residency.** Run the pipeline in-region (EU calls processed in the EU, India in India) and route LLM traffic to in-region endpoints. Partition queues by region and tenant so one large customer cannot starve others.

**Idempotency.** `call_id = hash(transcript)` (or the meeting ID) is the dedup key at every stage. Queues deliver at least once; idempotent writes make that safe. Task IDs are deterministic (`call_id-index`), so retries upsert instead of duplicating.

**Retries and failure handling.** Exponential backoff, model fallback and provider fallback (already built: best available Gemini → Groq → NVIDIA model) for 429/5xx and retired models. Validation failures get one repair pass, then go to a dead-letter queue for inspection instead of blocking the stream.

**Cost control.**
- Routing uses no LLM, so the expensive part runs once per call.
- Use a small, fast model first and escalate to a larger model only when validation or confidence fails.
- Chunk long calls; skip calls with no external participants; cache by `call_id`.
- Per-tenant token budgets and rate limits.
- Batch APIs for non-urgent back-fills.

**Human in the loop at scale.** The review queue is partitioned by team (Legal reviews Legal items) with SLAs. Every human override is logged as `(features, model suggestion, human choice)` and becomes training data to tune weights and thresholds per tenant.

**Monitoring.**
- Pipeline: queue depth, latency per stage, error and DLQ rates, cost per call.
- Quality: % auto-assigned vs reviewed, human override rate, evidence-not-found rate, schema-failure rate per model and prompt version (`PROMPT_VERSION` is stored for this).
- Business: time from call to task assigned, follow-ups completed on time, forecast accuracy over time.

**Security.** Transcripts contain customer PII and deal terms: encrypt at rest, role-based access, PII redaction before the LLM where required, and enterprise LLM agreements with zero data retention.

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **RevOps** | Revenue Operations: the team that runs the processes, data and tools behind sales, marketing and customer success |
| **AE (Account Executive)** | Salesperson who owns the deal and the customer relationship |
| **SE (Solutions Engineer)** | Technical presales: demos, proofs of concept, architecture |
| **Deal Desk** | Team that approves pricing, discounts and non-standard commercial terms |
| **CSM** | Customer Success Manager; owns existing customers, references, onboarding |
| **CRM** | Customer Relationship Management system (Salesforce, HubSpot) |
| **Opportunity / Deal** | A potential sale tracked in the CRM |
| **Deal stage** | Where a deal is: Discovery → Qualification → Demo → Proposal → Negotiation → Closed Won/Lost |
| **Pipeline** | All open deals and their value |
| **Forecast** | Prediction of which deals will close in a period |
| **Discovery call** | Early call to understand the customer's problems |
| **POC** | Proof of concept: a small trial to prove the product works |
| **Economic buyer** | Person who controls the budget and signs off |
| **Champion** | Person inside the customer who actively pushes for your product |
| **Technical evaluator** | Person who judges whether the product works technically |
| **MEDDICC** | Common qualification framework: Metrics, Economic buyer, Decision criteria, Decision process, Identify pain, Champion, Competition. The extraction schema covers most of these fields. |
| **Mutual action plan / close plan** | Shared, dated list of steps both sides agree to until signature |
| **Objection** | A concern raised by the buyer (price, security, fit) |
| **NDA / MSA** | Non-disclosure agreement / Master services agreement (main contract) |
| **DPA / SCCs** | Data processing agreement / Standard contractual clauses (GDPR, EU) |
| **BAA** | Business associate agreement (HIPAA, US healthcare) |
| **SOC 2** | Independent security audit report that buyers ask for |
| **Net 60** | Invoice payment due 60 days after issue |
| **Handoff** | Passing work from one team to another during a deal |

## 9. Limitations

- The 3 sample transcripts and the offline fixtures are written for the demo. The live LLM path is built and unit-tested with a fake client, but its output quality has to be judged on real calls.
- SQLite and Streamlit are single-user stand-ins for a real CRM and task system; nothing syncs to Salesforce, Jira or Slack.
- Workload is a simple open-task count; it ignores task size, due dates, out-of-office and time zones.
- Skill matching is keyword-based; synonyms ("redlines" vs "contract review") only match when they share words.
- One LLM call per transcript; very long calls (> ~1 hour) would need chunking.
- No auth, no PII redaction, no audio transcription (input is text).
- The live-run cap is per browser session, so a determined visitor can reset it by opening a new session; a real deployment would rate-limit per user or IP.

## 10. Next steps

1. Connect real sources and sinks: Zoom/Gong transcripts in; Salesforce opportunity fields, Jira/Slack tasks out.
2. Split `pipeline.py` into queue workers as described in section 7.
3. Embedding-based skill matching instead of keywords.
4. Learn routing weights from reviewer overrides.
5. Follow-up tracker: alert the AE when a task or customer commitment passes its due date.
6. An evaluation set of labelled calls to compare models and prompt versions on extraction precision and recall.
