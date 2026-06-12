# Accountability Agent — v1 Build Brief

> Source-of-truth spec. Feed this to Claude Code / Antigravity as project context. Keep it updated as the build evolves (master-prompt rule #5: maintain running project state).

## What it is
A proactive, memory-driven accountability coach. Single user (you). Strict mentor persona. You give it a goal once; it checks in daily, remembers every commitment and excuse, and confronts you with your own history when you slip. **The product is the memory.**

## v1 scope
**In:**
- Telegram chat interface
- **Natural, guided onboarding** — conversational, no rigid format; the agent extracts profile fields in the background while making sure every key field is covered in one sitting
- **Multimodal input** — understands **photos** and **documents** (via Gemini), using an interpret → confirm → log flow (e.g. a gym photo → "Looks like you hit the gym — logging today's workout?")
- Daily proactive check-in
- Persistent memory (semantic + episodic) with semantic recall
- Strict accountability persona that confronts using past history
- Journal/vent mode (stores, never judges)
- Eval harness against synthetic histories

**Out (later / never):**
- Workout-plan generation (optional future add-on)
- Multi-user / accounts
- Behavior-gap auto-triggers (layer on after v1; v1 = scheduled)
- Voice notes (audio) — not in v1; photos + documents only

**Added in v2:**
- **External cloud database** — Supabase Postgres + pgvector (replaces local SQLite + Chroma); memory is machine-independent and the bot is deploy-ready for 24/7 hosting.
- **General recurring tasks** — the user can ask in plain English for any repeating delivery (e.g. "5 vocab words in sentences every day at 8am"); the agent confirms, schedules, and delivers it, surviving restarts. (This supersedes the original "no personal-assistant breadth / vocab is dead" line — it is now an explicit, scoped feature.)
- **24/7 hosting** — the app is stateless (all state in Supabase) and containerized (`Dockerfile`), so it can run on an always-on host independent of any laptop. *Status: ✅ **deployed and running 24/7** on AWS EC2 (t3.micro, Docker with auto-restart, reboot-tested) as of 2026-06-13. The local machine is no longer required. See IMPLEMENTATION_PLAN v2 addendum for the deployment record.*

## Conversation & input design (how it must *feel*)

The product lives or dies on the interaction feeling human, not like a form.

### Onboarding — guided but natural
- **No rigid Q&A, no fixed format.** You just talk. The agent extracts the profile
  fields (goal, target metrics, current stats, schedule, persona prefs) *silently
  in the background* from natural conversation.
- It is **guided**: it makes sure every key field is covered in one sitting, asking
  a natural follow-up only for what is still genuinely missing — never an
  interrogation, never "Question 1 of 5".
- Onboarding completes when the agent has enough to coach, then it transitions
  seamlessly into normal accountability mode. The profile keeps refining over time
  as more is mentioned.

### Multimodal input — photos + documents
- **Photos:** send a picture (e.g. of the gym, a meal, a run-tracker screenshot) and
  the agent understands it via Gemini vision. A gym photo → understood as "went to
  the gym."
- **Documents:** send a PDF/text file (e.g. a workout or meal plan) and the agent
  reads it, can use it to inform the profile/plan, and can reference it later.
- **Interpret → confirm → log:** the agent states its interpretation and confirms
  before committing it to memory ("Looks like you hit the gym — logging today's
  workout, right?"). Confirmed media becomes an episodic entry stored as a **text
  description** (so it is embeddable and recallable like any other memory). A
  correction re-interprets instead of logging the wrong thing.
- Media flows through the same loop as text: classify → write episodic → retrieve →
  respond/confront.

## Stack (v1 defaults)
- **Surface:** Telegram bot (`python-telegram-bot`). Free, native push, zero frontend.
- **Brain:** cheapest capable LLM tier via API. **Build decision: Gemini `gemini-2.5-flash` (free tier)** — **natively multimodal** (vision + document understanding), which is what powers the photo/document features — wrapped in a provider-agnostic client so Groq/Anthropic swap via config. (Anthropic has no ongoing free tier.)
- **Memory (v2):** Supabase **Postgres + pgvector** — structured memory (facts, event log, commitments, tasks) *and* semantic vector recall in one managed cloud DB. (v1 used local SQLite + Chroma files; replaced for portability + 24/7 hosting.)
- **Embeddings (v2):** Gemini `gemini-embedding-001` @ 768 dims via API — free tier, no heavy local model. (v1 used local `sentence-transformers`.)
- **Heartbeat:** built-in `python-telegram-bot` JobQueue (APScheduler) for the daily trigger. Runs locally now; same process deploys to a free always-on host later.
- **Language:** Python.

## Memory schema (the core — get this right, it's the differentiator)
**1. Profile / semantic memory** (stable facts, updated on change):
goal(s), target metrics, current stats, plan/schedule, persona prefs.

**2. Episodic memory** (timestamped stream — one row per interaction):
`{ id, timestamp, type, content, tags }`
`type ∈ { commitment, action_report, excuse, journal, agent_message }`

**3. Derived / pattern memory** (consolidated insights, generated weekly):
e.g. "skips Mondays", "blames work travel", "motivation dips after rest days".

**Retrieval:** when responding/confronting, pull episodic entries by semantic similarity + recency + importance (memory-stream pattern). Example: user reports a skip → retrieve past skips + past consistency commitments → confront with the specific contradiction.

## Agent loop (daily)
1. Cron fires → agent sends daily check-in.
2. User replies (or doesn't — non-response is itself a signal). A reply may be
   text, a **photo**, or a **document** — media is interpreted (Gemini) and, once
   confirmed, treated as a normal reply.
3. Classify the message (action / excuse / commitment / journal).
4. Write to episodic memory; update profile if stats/goal changed.
5. Retrieve relevant past memory.
6. Decide: on track or slipping? → encourage or confront (strict persona, history as ammunition).
7. Respond.
8. Weekly: consolidate patterns → derived memory + review message + renegotiate commitments.

**Two modes:** `accountability` (default — pushes) vs `journal` (e.g. `/journal` command — stores, no judgment, no push). Both write to memory; only accountability mode confronts.

## Eval (do NOT skip — separates "engineered" from "vibe-coded")
- Build synthetic user histories with patterns + commitments deliberately planted.
- Measure: (a) does retrieval surface the *right* past entries? (b) does the agent catch the contradiction/slippage?
- Report precision of retrieval + slippage-detection accuracy → "Evaluated against ground truth, here's the number."

> **Build status note:** v1 implementation pass covers ship-sequence steps 1–7. Step 8 (eval harness) is deferred to a later pass.

## Build order (ship sequence)
1. Telegram echo bot — surface works.
2. Wire in the LLM — it's a chatbot.
3. Add SQLite memory, read/write each turn — it remembers across sessions.
4. Add embeddings + Chroma retrieval — it recalls by meaning.
5. Add the daily cron trigger — now it's proactive → an agent.
6. Add confrontation/decision logic + strict persona — now it's the coach. **← v1 ships here.**
7. Weekly pattern consolidation.
8. Eval harness. *(deferred)*
