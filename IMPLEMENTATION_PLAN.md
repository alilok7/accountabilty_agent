# Accountability Agent — Implementation Plan

> **Purpose:** the complete, self-contained engineering plan. Any agent (Claude
> Code, Antigravity/Gemini, etc.) should be able to build v1 from this document
> alone. It describes **HOW** to build. For **WHAT/WHY** (product requirements),
> see [AccountabilityAgent-Spec.md](AccountabilityAgent-Spec.md). For cross-agent
> status, see [agent-status.md](agent-status.md). For rationale/learnings, see
> [LEARNINGS.md](LEARNINGS.md).

---

> ⚠️ **v1 vs v2:** Sections 0–§15 below describe the original **v1** build
> (SQLite + Chroma + local `sentence-transformers`). The current architecture is
> **v2** — see the [**v2 Addendum**](#v2-addendum--cloud-db-recurring-tasks-deploy-ready)
> at the end of this file, which supersedes any v1 mention of `memory/vector.py`,
> Chroma, or local embeddings. v1 sections are kept for historical context.

## 0. Decisions locked (do not re-litigate)

- **Scope this pass:** ship-sequence steps **1–7** (full v1 + weekly
  consolidation). **Step 8 (eval harness) is deferred.**
- **Layout:** standard Python package (NOT the DOE 3-layer framework).
- **LLM brain:** **Gemini `gemini-2.5-flash`** (free tier), behind a
  provider-agnostic client so Groq/Anthropic swap via env config. Anthropic has
  no ongoing free tier.
- **Structured memory:** SQLite (stdlib `sqlite3`) — `profile`, `episodic`,
  `derived` tables.
- **Vector memory:** Chroma (local, persistent) with **local**
  `sentence-transformers` embeddings (`all-MiniLM-L6-v2`). SQLite and Chroma are
  kept in sync on every episodic write. Chroma's bundled default embedding
  function (same model via ONNX) is an accepted lighter fallback.
- **Heartbeat:** `python-telegram-bot` built-in **JobQueue** (APScheduler). No
  external cron. Long-polling transport (no public webhook needed).
- **Single user.** No auth, no accounts.
- **Onboarding:** **guided but natural** — LLM-driven conversation that extracts
  profile fields in the background and ensures full coverage in one sitting. **No
  rigid step-machine, no fixed-format questions.**
- **Multimodal input:** **photos + documents** (no voice in v1), understood via
  Gemini, using an **interpret → confirm → log** flow. Media is stored as a text
  description so it is embeddable/recallable like any other memory.

---

## 0b. Prompt Contract — Onboarding & Multimodal (the at-risk features)

Per `Prompt Contracts.md`, the two features the user has been burned on before are
locked to an explicit contract. Treat every FAILURE line as "not done."

**GOAL:** A first-time user can `/start`, hold a *normal conversation*, and end up
with a fully-populated `profile` (goal, target_metrics, current_stats, schedule,
persona_prefs) without ever being asked to use a fixed format. The same user can
send a **photo** or a **document** at any time; the agent interprets it, confirms
its reading, and on confirmation logs an episodic entry whose text description is
recallable later.

**CONSTRAINTS:**
- Onboarding is LLM-driven, **not** a hard-coded question sequence / `onboarding_step` machine.
- No new paid dependency; media understanding uses the existing Gemini client.
- Media is **never** logged before the user confirms the interpretation.
- The raw image/file is not required to be stored; the *text description* is what
  enters SQLite + Chroma.
- Works on Windows + long polling, single bot instance.

**FORMAT:**
- `onboarding.py` module (guided-natural extraction) replacing the step-machine.
- `media.py` (or `bot.py` handlers) for `PHOTO` + `Document` → `llm.describe_media()`.
- `profile` gains `onboarding_complete` (bool) and `pending_action` (json: a
  proposed episodic entry awaiting yes/no) — see §4.

**FAILURE (any of these = not done):**
- Onboarding asks numbered/fixed-format questions or feels like a form.
- A required profile field is silently left empty with no natural follow-up.
- A photo/document is logged to memory without an interpretation + confirmation step.
- A confirmed gym photo does **not** produce a recallable `action_report` memory.
- Media interpretation crashes the handler instead of degrading gracefully.
- Onboarding never "completes" (bot stays stuck in intake and never coaches).

---

## 1. Full stack

| Layer | Choice | Notes |
|-------|--------|-------|
| Surface | `python-telegram-bot[job-queue]` 21.x (async) | long polling; JobQueue for proactivity |
| Brain | Gemini `gemini-2.5-flash` via `google-genai` | provider-agnostic wrapper |
| Structured memory | SQLite via stdlib `sqlite3` | file at `data/agent.db` |
| Vector memory | `chromadb` 0.5.x (PersistentClient) | dir `data/chroma` |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` | local, free; ONNX fallback |
| Config | `python-dotenv` | reads `.env` |
| Language | Python 3.11 | |

`requirements.txt` (already created):
```
python-telegram-bot[job-queue]==21.6
google-genai==0.3.0
chromadb==0.5.5
sentence-transformers==3.0.1
python-dotenv==1.0.1
```

---

## 2. Directory layout

```
TELEBOT/
  accountability_agent/
    __init__.py
    config.py            # Settings dataclass loaded from .env
    bot.py               # main entry: Application, handlers, command registration
    llm.py               # LLMClient interface + GeminiClient (+ provider switch)
    persona.py           # system prompts: accountability (strict) / journal (neutral) / onboarding
    onboarding.py        # guided-natural intake: extract profile fields from chat
    media.py             # photos + documents -> Gemini interpretation -> confirm
    classify.py          # classify_message() -> action|excuse|commitment|journal
    coach.py             # generate_reply(): retrieve + decide + persona response
    consolidate.py       # weekly: derive patterns -> derived memory + review text
    scheduler.py         # register_jobs(): daily check-in + weekly review jobs
    memory/
      __init__.py
      db.py              # connect(), init_db(), schema DDL
      store.py           # profile + episodic + derived CRUD
      vector.py          # Chroma collection, embed + upsert + query
      retrieval.py       # recall(): semantic + recency + importance scoring
  data/                  # created at runtime; gitignored
  tools/
    smoke_retrieval.py   # tiny manual check (NOT the eval harness)
  requirements.txt       # done
  .env.example           # done
  .gitignore             # done
  README.md              # setup + run instructions
  AccountabilityAgent-Spec.md   # done (the WHAT/WHY)
  IMPLEMENTATION_PLAN.md        # this file (the HOW)
  LEARNINGS.md                  # done
  agent-status.md               # done
```

---

## 3. Configuration (`config.py`)

Load once at startup into a frozen dataclass `Settings`:

| Field | Env var | Default |
|-------|---------|---------|
| `telegram_token` | `TELEGRAM_BOT_TOKEN` | — (required) |
| `gemini_api_key` | `GEMINI_API_KEY` | — (required if provider=gemini) |
| `llm_provider` | `LLM_PROVIDER` | `gemini` |
| `llm_model` | `LLM_MODEL` | `gemini-2.5-flash` |
| `db_path` | `DB_PATH` | `data/agent.db` |
| `chroma_path` | `CHROMA_PATH` | `data/chroma` |
| `checkin_time` | `CHECKIN_TIME` | `09:00` |
| `timezone` | `TIMEZONE` | `Asia/Kolkata` |
| `weekly_day` | `WEEKLY_DAY` | `6` (Sun) |
| `weekly_time` | `WEEKLY_TIME` | `18:00` |

`load_settings() -> Settings`. Create parent dirs for `db_path`/`chroma_path`.
Fail fast with a clear message if a required var is missing.

---

## 4. Memory schema (SQLite — the core)

`memory/db.py` — `init_db()` runs this DDL (idempotent, `CREATE TABLE IF NOT EXISTS`):

```sql
CREATE TABLE IF NOT EXISTS profile (
  user_id        INTEGER PRIMARY KEY,   -- telegram user id (single user)
  chat_id        INTEGER,               -- where to push proactive messages
  goals          TEXT,                  -- json list
  target_metrics TEXT,                  -- json object
  current_stats  TEXT,                  -- json object
  schedule       TEXT,                  -- free text plan/schedule
  persona_prefs  TEXT,                  -- free text tone preferences
  mode           TEXT DEFAULT 'accountability',  -- accountability | journal
  onboarding_complete INTEGER DEFAULT 0,  -- 0 during guided-natural intake, 1 after
  pending_action TEXT,                  -- json: a proposed episodic entry awaiting yes/no confirmation (media interpret->confirm->log)
  updated_at     TEXT
);

CREATE TABLE IF NOT EXISTS episodic (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp  TEXT NOT NULL,             -- ISO-8601 UTC
  type       TEXT NOT NULL,             -- commitment|action_report|excuse|journal|agent_message
  content    TEXT NOT NULL,
  tags       TEXT,                      -- json list
  importance REAL DEFAULT 0.5           -- 0..1
);
CREATE INDEX IF NOT EXISTS idx_episodic_ts   ON episodic(timestamp);
CREATE INDEX IF NOT EXISTS idx_episodic_type ON episodic(type);

CREATE TABLE IF NOT EXISTS derived (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  pattern    TEXT NOT NULL,             -- e.g. "skips Mondays"
  evidence   TEXT                       -- json: list of episodic ids / quotes
);
```

`memory/store.py` functions:
- `get_profile(conn) -> dict | None`
- `upsert_profile(conn, **fields)` — merge + set `updated_at`
- `set_mode(conn, mode)` / `set_onboarding_complete(conn, bool)`
- `set_pending_action(conn, dict|None)` / `get_pending_action(conn) -> dict|None`
  — holds the proposed episodic entry between media interpretation and confirmation
- `add_episodic(conn, type, content, tags=None, importance=0.5) -> int`
  → inserts row, returns id. **Caller must then upsert to Chroma** (or this fn
  calls `vector.upsert(id, content, meta)` directly — see §6).
- `recent_episodic(conn, days=None, types=None, limit=50) -> list[dict]`
- `add_derived(conn, pattern, evidence)` / `recent_derived(conn, limit=20)`

JSON columns are dumped/loaded at the store boundary so callers see Python objects.

---

## 5. LLM layer (`llm.py`)

```python
class LLMClient(Protocol):
    def complete(self, system: str, messages: list[dict]) -> str: ...
    # messages = [{"role": "user"|"model", "content": str}, ...]
    def complete_json(self, system: str, prompt: str) -> dict: ...
    # JSON-only call used by onboarding extraction + classification (parse + repair)
    def describe_media(self, prompt: str, media: list[dict]) -> str: ...
    # media = [{"mime_type": str, "data": bytes}] ; returns a text interpretation

class GeminiClient:
    def __init__(self, api_key: str, model: str): ...
    def complete(self, system, messages) -> str:
        # google-genai: client.models.generate_content(
        #   model=..., config={system_instruction: system}, contents=[...])
        # return response.text
    def describe_media(self, prompt, media) -> str:
        # contents = [types.Part.from_bytes(data=m["data"], mime_type=m["mime_type"])
        #             for m in media] + [prompt]
        # Gemini 2.5 Flash is natively multimodal: handles images AND PDFs inline.

def get_client(settings) -> LLMClient:
    # switch on settings.llm_provider; default gemini.
    # Leave stubs/raises for "groq"/"anthropic" so swap is a known extension point.
```

Used by `onboarding.py`, `media.py`, `classify.py`, `coach.py`, `consolidate.py`.
Keep all provider specifics inside this file. Add a thin retry/timeout and a
graceful fallback string if the API errors (so the bot never goes silent).

---

## 6. Vector memory (`memory/vector.py`)

- `get_collection(settings)` → `chromadb.PersistentClient(path=settings.chroma_path)`,
  `get_or_create_collection("episodic", embedding_function=EF)`.
- `EF`: `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")`. If torch
  install is problematic, fall back to Chroma's default EF (documented in LEARNINGS).
- `upsert(collection, episodic_id, content, metadata)` — `metadata =
  {"episodic_id": id, "type": ..., "timestamp": ..., "importance": ...}`,
  `ids=[str(episodic_id)]`.
- `query(collection, text, k=20) -> list[{episodic_id, content, distance, metadata}]`.

**Sync rule:** every `add_episodic` write is mirrored with a `vector.upsert`.
SQLite is the source of truth; Chroma is the searchable copy.

## 7. Retrieval (`memory/retrieval.py`) — memory-stream pattern

```python
def recall(conn, collection, query_text, k=5, now=None) -> list[dict]:
    # 1. candidates = vector.query(collection, query_text, k=30)
    # 2. for each candidate, score =
    #       w_sim * similarity            # 1 - normalized distance
    #     + w_rec * recency               # exp(-age_hours / HALFLIFE)
    #     + w_imp * importance            # stored 0..1
    #    defaults: w_sim=1.0, w_rec=0.5, w_imp=0.5 ; HALFLIFE ~ 72h
    # 3. sort desc, return top-k with their episodic rows (join by episodic_id)
```

This is what surfaces "past skips + past consistency commitments" when the user
reports a new skip.

---

## 8. Persona (`persona.py`)

System prompts as constants + small builders that inject state/memory:

- `ACCOUNTABILITY_SYSTEM` — strict mentor. Rules: direct, no coddling, cite the
  user's own words/history as ammunition, hold them to stated commitments, brief.
- `JOURNAL_SYSTEM` — neutral listener. Rules: reflect, never judge, never push,
  acknowledge and store.
- `ONBOARDING_SYSTEM` — warm but focused intake coach. Rules: **converse like a
  human**, never use numbered/fixed-format questions, weave at most one natural
  follow-up per turn toward whatever profile field is still missing, and stop
  asking once coverage is complete. Explicitly told *not* to interrogate.
- `build_coach_prompt(profile, retrieved, classification)` → returns the system
  string + the user turn, embedding the retrieved memories as context (quoted with
  dates) and the user's goal/commitments.

---

## 8b. Onboarding (`onboarding.py`) — guided but natural

Replaces the old fixed-step intake. The agent holds a real conversation; we
extract the structured profile in the background and only nudge toward what is
still missing.

```python
REQUIRED_FIELDS = ["goals", "target_metrics", "current_stats", "schedule", "persona_prefs"]

async def handle_onboarding(conn, llm, user_text) -> str:
    profile = get_profile(conn) or {}
    known   = {f: profile.get(f) for f in REQUIRED_FIELDS}
    missing = [f for f in REQUIRED_FIELDS if not known.get(f)]

    # ONE LLM call does both jobs: converse + extract.
    result = llm.complete_json(
        system = ONBOARDING_SYSTEM,
        prompt = build_onboarding_prompt(known, missing, user_text),
    )
    # result = {"extracted": {field: value, ...},   # only fields present this turn
    #           "reply": "<natural conversational reply>",
    #           "complete": bool}                    # model judges coverage

    if result["extracted"]:
        upsert_profile(conn, **result["extracted"])

    # Completion = model says complete OR all REQUIRED_FIELDS now non-empty.
    if result["complete"] or not _still_missing(conn):
        set_onboarding_complete(conn, True)
        # append a short, natural transition into coaching to the reply

    return result["reply"]
```

- **No numbered questions.** `ONBOARDING_SYSTEM` forbids form-like behavior; the
  follow-up is at most one natural question per turn, only for a `missing` field.
- **Guided:** because we pass `missing`, the model keeps steering until coverage
  is complete in one sitting, then transitions seamlessly into accountability mode.
- **Background extraction:** the user never sees field names; they just talk.
- Robustness: `complete_json` must tolerate/repair non-JSON model output (extract
  the first JSON object; on failure, keep the turn conversational and retry next msg).

## 8c. Multimodal input (`media.py`) — photos + documents, interpret → confirm → log

Two new Telegram handlers feed into one media pipeline.

```python
# bot.py:
#   MessageHandler(filters.PHOTO, on_photo)
#   MessageHandler(filters.Document.ALL, on_document)

async def handle_media(conn, llm, file_bytes, mime_type, caption) -> str:
    interpretation = llm.describe_media(
        prompt = MEDIA_PROMPT(caption),   # "Describe what this shows as an
                                          #  accountability event, 1-2 sentences."
        media  = [{"mime_type": mime_type, "data": file_bytes}],
    )
    # Stage a proposed episodic entry; DO NOT write to memory yet.
    pending = {"type": "action_report", "content": interpretation,
               "tags": ["media", "image" or "document"], "importance": 0.6}
    set_pending_action(conn, pending)
    return f"{interpretation}\n\n(Logging this as today's update — yes/no?)"
```

**Confirmation is handled in the normal text path** (`coach.handle_user_message`):

```python
pending = get_pending_action(conn)
if pending is not None:
    if affirmative(user_text):
        eid = add_episodic(conn, **pending)     # + vector upsert (sync rule §6)
        set_pending_action(conn, None)
        # then respond in persona, now that the event is real memory
    elif negative_or_correction(user_text):
        # re-interpret using the correction, or discard; never log the wrong thing
        set_pending_action(conn, None)
```

- **Photos:** downloaded via `file.download_as_bytearray()`; `mime_type="image/jpeg"`.
- **Documents:** PDFs/text via the same path; Gemini reads them inline. A plan-like
  doc can additionally update `profile.schedule`/`goals` (offered, then confirmed).
- **Storage:** only the **text interpretation** enters SQLite + Chroma — embeddable
  and recallable like any other memory. Raw files are not required to be persisted.
- **Never log before confirm** (FAILURE clause in §0b). Graceful failure: if Gemini
  errors on the media, apologize and ask the user to describe it in text instead.

## 9. Classification (`classify.py`)

```python
def classify_message(llm, text) -> dict:
    # returns {"type": one of action_report|excuse|commitment|journal,
    #          "tags": [...], "importance": 0..1}
    # Primary: LLM with a tight JSON-only instruction.
    # Fallback: keyword heuristic (e.g. "didn't"/"couldn't"/"too busy" -> excuse;
    #           "i will"/"i'll"/"commit" -> commitment; "did"/"done"/"finished"
    #           -> action_report) so it works even if the API hiccups.
```

In **journal mode**, skip classification and force `type="journal"`.

---

## 10. Coach decision (`coach.py`)

```python
async def handle_user_message(ctx, conn, collection, llm, text):
    profile = get_profile(conn)

    # 0. Still onboarding? -> guided-natural intake (no rigid form).
    if not profile.onboarding_complete:
        return await handle_onboarding(conn, llm, text)

    # 1. A media interpretation is awaiting yes/no? -> resolve it first (§8c).
    if get_pending_action(conn) is not None:
        return resolve_pending_action(conn, collection, llm, text)

    if profile.mode == 'journal':
        add_episodic(conn, 'journal', text, importance=0.3)  # + vector upsert
        return JOURNAL reply via llm (neutral, no confrontation)
    cls = classify_message(llm, text)
    eid = add_episodic(conn, cls.type, text, cls.tags, cls.importance)  # + upsert
    maybe update profile (if stats/goal stated)
    retrieved = recall(conn, collection, text, k=5)
    decision = on_track or slipping  # heuristic: excuse/skip + contradicting
                                     # past commitment in `retrieved` -> confront
    reply = llm.complete(build_coach_prompt(profile, retrieved, cls))
    add_episodic(conn, 'agent_message', reply, importance=0.2)  # + upsert
    return reply
```

The confrontation is driven by `retrieved` containing a prior commitment that the
current excuse contradicts; the strict persona is told to name that specific
contradiction.

---

## 11. Bot surface (`bot.py`)

- Build `Application` from `settings.telegram_token` with JobQueue enabled.
- Handlers:
  - `/start` → create/seed the `profile` row, store `chat_id` + `user_id`, set
    `onboarding_complete=0`, send a warm natural opener. **No question list** — the
    *next* text messages flow into `handle_onboarding` (guided-natural, §8b).
  - `/goal` → update goal. `/status` → show profile + recent commitments.
  - `/journal` → `set_mode('journal')`, confirm. `/coach` → `set_mode('accountability')`.
  - `/checkin` → **debug**: trigger the daily check-in immediately.
  - `MessageHandler(filters.TEXT & ~COMMAND)` → `coach.handle_user_message`
    (which itself routes to onboarding / pending-confirmation / journal / coach — §10).
  - `MessageHandler(filters.PHOTO, on_photo)` → download bytes → `media.handle_media`.
  - `MessageHandler(filters.Document.ALL, on_document)` → download bytes →
    `media.handle_media`. (Both then await the user's yes/no via the text path.)
- On startup: `init_db()`, build Chroma collection, `register_jobs()`.
- Entry: `python -m accountability_agent.bot`.

## 12. Scheduling (`scheduler.py`)

- `register_jobs(application, settings)`:
  - `job_queue.run_daily(daily_checkin, time=checkin_time@tz)` — builds a
    persona check-in referencing recent open commitments, `bot.send_message(chat_id)`.
  - `job_queue.run_daily(weekly_review, time=weekly_time@tz, days=(weekly_day,))`
    — calls `consolidate.run`.
- Both pull `chat_id` from `profile`; no-op (log) if onboarding incomplete.

## 13. Weekly consolidation (`consolidate.py`)

```python
def run(conn, collection, llm) -> str:
    entries = recent_episodic(conn, days=7)
    patterns = llm summarize entries -> list of {pattern, evidence_ids}
    for p in patterns: add_derived(conn, p.pattern, p.evidence)
    review = llm compose review message (wins, slips, named patterns,
             prompt to renegotiate commitments)
    return review   # scheduler sends it
```

---

## 14. Build order (execution sequence)

1. **Scaffold + docs** — ✅ done (requirements, .env.example, .gitignore, spec,
   agent-status, LEARNINGS, this plan). Still to add: `README.md`,
   package `__init__.py` files.
2. **Echo bot** — `config.py`, `bot.py` with `/start` + echo `MessageHandler`.
   *Verify:* bot replies in Telegram.
3. **Wire LLM** — `llm.py` + `persona.py`; replies go through Gemini.
   *Verify:* bot answers in persona voice.
4. **SQLite memory** — `memory/db.py`, `memory/store.py`; each turn writes
   `episodic`. *Verify:* rows exist; survives restart.
4b. **Guided-natural onboarding** — `onboarding.py` + `ONBOARDING_SYSTEM`; `/start`
    then free conversation fills `profile` in the background, completes in one
    sitting, transitions to coaching. *Verify:* no fixed-format questions; profile
    fully populated; `onboarding_complete` flips to 1.
5. **Chroma retrieval** — `memory/vector.py`, `memory/retrieval.py`; upsert on
   write, `recall()` each turn. *Verify:* `tools/smoke_retrieval.py` surfaces a
   planted skip.
6. **Daily check-in** — `scheduler.py` + `/checkin` debug. *Verify:* proactive
   message references recent commitments.
7. **Classify + coach + strict persona** — `classify.py`, `coach.py`.
   **← v1 ships here.** *Verify:* commitment-then-excuse triggers a confrontation
   citing the specific prior commitment.
7b. **Multimodal (photos + documents)** — `media.py` + `llm.describe_media` +
    PHOTO/Document handlers + pending-confirmation path. *Verify:* a gym photo →
    interpret → confirm → recallable `action_report` memory.
8. **Weekly consolidation** — `consolidate.py` + weekly job. *Verify:* `derived`
   rows written; review message sent.

*(Step 8 of the brief — the eval harness — is intentionally out of scope.)*

---

## 15. Verification (end-to-end, manual)

1. `pip install -r requirements.txt`; `cp .env.example .env`; set
   `TELEGRAM_BOT_TOKEN` (@BotFather) and `GEMINI_API_KEY` (aistudio.google.com).
2. `python -m accountability_agent.bot`; `/start` then **just chat naturally**
   ("I want to get back to the gym, aiming 4x a week, currently doing nothing") →
   profile fields fill in the background with **no fixed-format questions**;
   `onboarding_complete` → 1; `chat_id` written.
3. Send a commitment ("I'll run every day this week"), then later an excuse
   ("skipped today, too busy") → episodic rows written, Chroma upserted, coach
   **confronts with the specific past commitment**.
4. **Send a photo of a gym/run/meal** → agent interprets ("Looks like you hit the
   gym…"), asks to confirm; reply "yes" → a recallable `action_report` memory is
   written. **Send a PDF plan** → agent reads it and offers to use it.
5. `/journal`, then vent → stored as `type=journal`, bot does **not** judge/push.
6. `/checkin` → proactive check-in referencing recent commitments.
7. Trigger weekly job (temporarily) → `derived` rows + review message.
8. Restart process → memory persists (SQLite + Chroma on disk); prior context recalled.

---

## 15b. Defensive design — avoid the errors from the last build

The user hit unspecified errors building this before. We harden against the usual
suspects up front (and log anything new in `LEARNINGS.md`):

- **Heavy install / Windows wheels (`sentence-transformers`→torch).** If install
  is painful, drop `sentence-transformers` and use **Chroma's built-in default
  embedding function** (same `all-MiniLM-L6-v2` via ONNX, no torch). Same recall,
  far lighter. Pin versions in `requirements.txt`. Document the swap in LEARNINGS.
- **Telegram "Conflict: terminated by other getUpdates".** Only ever run **one**
  bot instance against a token. Use long polling (no webhook). `/start` is the only
  way the bot learns `chat_id` — proactive sends fail silently without it, so guard
  jobs with "is onboarding complete / chat_id known?".
- **LLM auth/quota.** Validate `GEMINI_API_KEY` at startup; wrap every LLM call in
  try/except with a graceful fallback string so a quota blip never crashes a handler.
- **JSON from the LLM.** `complete_json` must extract the first JSON object and
  repair/retry — never assume clean JSON (onboarding + classification depend on it).
- **SQLite + async.** `python-telegram-bot` is async; SQLite is sync. Use a
  short-lived connection per handler (or `check_same_thread=False` + a lock); keep
  writes tiny to avoid `database is locked`.
- **SQLite ⇄ Chroma drift.** Every `add_episodic` must upsert to Chroma in the same
  call path; on restart, Chroma reloads from `data/chroma`. If they desync, SQLite
  is truth — a rebuild script can re-embed all episodic rows.
- **Timezone.** JobQueue times are tz-aware; pass a real IANA zone (`TIMEZONE`) or
  the daily check-in fires at the wrong hour.
- **Media download size.** Telegram bot files are capped (~20 MB); reject oversized
  files with a friendly message instead of erroring.

## 16. Open extension points (post-v1)

- **Eval harness (brief step 8):** synthetic histories with planted patterns;
  measure retrieval precision + slippage-detection accuracy.
- **Provider swap:** implement `GroqClient` / `AnthropicClient` in `llm.py`.
- **Always-on hosting:** deploy the same process to a free always-on host.
- **Behavior-gap auto-triggers** (beyond scheduled check-ins).

---

## v2 Addendum — cloud DB, recurring tasks, deploy-ready

Built on top of v1. See `AccountabilityAgent-Spec.md` (Added in v2) and Learned
Rules 7–10 in `CLAUDE.md`.

**Memory → Supabase Postgres + pgvector (replaces SQLite + Chroma).**
- `memory/db.py`: `psycopg` connection (`register_vector`), schema for
  `profile/episodic/derived/tasks`; `episodic.embedding vector(768)` with an HNSW
  cosine index. `init_db` creates the `vector` extension first.
- `memory/store.py`: same function names as v1; `?`→`%s`, JSON→`JSONB` (psycopg
  `Jsonb`), inserts use `RETURNING`, timestamps returned as ISO strings for parity.
  `semantic_candidates()` runs `ORDER BY embedding <=> %s`. Adds task CRUD.
- `memory/embeddings.py`: `gemini-embedding-001` @ `output_dimensionality=768`
  (768 keeps under pgvector's 2000-dim index cap), best-effort (returns None on
  failure so the row still saves). `memory/retrieval.py` keeps the v1 scoring.

**LLM:** `google-genai` ≥2.x; every generate call sets
`thinking_config=ThinkingConfig(thinking_budget=0)`. Primary `gemini-2.5-flash`,
fallback `gemini-2.5-flash-lite`.

**Recurring tasks (general):** `tasks` table. `classify.detect_task_intent` (gated by
a keyword pre-filter to avoid an LLM call on every message) → confirm via the
pending-action flow (`kind=task`) → `scheduler.schedule_task` registers a
`run_daily` job; `register_jobs` re-registers all active tasks on startup.
`/tasks` lists; `/tasks cancel <id>` deactivates.

**Config/secrets:** `DATABASE_URL` (Supabase pooler URI) + `EMBED_MODEL` required;
DB_PATH/CHROMA_PATH removed.

**Deploy-ready:** `Dockerfile` (`python:3.11-slim`, long-polling worker). State is
fully in Supabase, so the container is stateless/portable. Avoid sleep-on-idle
tiers — they break the in-process scheduler.

**Status (2026-06-13):** v2 is complete, verified live against Supabase, published
to the public repo `alilok7/accountabilty_agent`, and **running locally**
(`https://t.me/ali_acccoach_bot`). Remaining: stand up a 24/7 host.

**Hosting — ✅ DEPLOYED (2026-06-13): AWS EC2, 24/7.**
- **Host:** EC2 `t3.micro`, us-east-1, Ubuntu 24.04, on the AWS free plan
  (~$100 credits ≈ 6 months; free plan cannot be charged). Provisioned via `boto3`
  (key pair import, SSH-only security group, 15 GB gp3) with a temporary IAM key.
- **Runtime:** Docker — `docker run -d --name telebot --restart unless-stopped
  --env-file .env telebot`. Docker enabled at boot; 1 GB swap added.
  **Reboot-tested:** instance reboot → container auto-recovers and resumes polling.
- **Networking fix:** Supabase's direct host is IPv6-only → from the IPv4-only VPC
  use the **session pooler** (`postgres.<ref>@aws-1-ap-southeast-1.pooler.supabase.com:5432`).
- **Secrets:** `.env` scp'd to the server (chmod 600), injected at runtime; verified
  **not** baked into the image. `.dockerignore` added as defense-in-depth.
- **Token strategy:** one bot, host-only — local instance stopped (Telegram 409 rule).
- **Verified from the server:** Gemini completion, 768-dim embeddings, Postgres via
  pooler, Telegram getUpdates 200s, daily job 09:30 Asia/Kolkata + weekly Sun 18:00.
- **Migration path** (when AWS free ends): GCP always-free `e2-micro` — stateless
  redeploy (~10 min): install Docker, clone repo, scp `.env`, same `docker run`.
- (Context kept: GitHub can't host a persistent process; Render free sleeps;
  Railway ≈ $5/mo; Oracle signup failed for this user.)
