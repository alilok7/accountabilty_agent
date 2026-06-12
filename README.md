# Accountability Agent — Telegram Bot

A proactive, memory-driven accountability coach that runs as a Telegram bot.
Single user. Strict mentor persona. **The product is the memory:** it remembers
every commitment and excuse and confronts you with your own history when you slip.

## Features

- **Natural onboarding** — just talk, no forms; the agent extracts your goals in the background
- **Persistent semantic memory** — Postgres + **pgvector**: it recalls past commitments *by meaning* and throws them back at you when you make excuses
- **Multimodal input** — send photos (gym selfie, meal) or documents (workout plan); the agent interprets them (interpret → confirm → log)
- **Daily check-ins & weekly reviews** — proactive push notifications referencing your real activity and consolidated patterns
- **Recurring tasks** — tell it *"give me 5 vocab words in sentences every day at 8am"* and it schedules and delivers automatically (survives restarts). Manage with `/tasks`
- **Journal mode** — `/journal` switches to a neutral listener; `/coach` switches back

## Stack

| Layer | Choice |
|-------|--------|
| Surface | Telegram (`python-telegram-bot`, long-polling + JobQueue) |
| Brain | Google **Gemini 2.5 Flash** (free tier), provider-agnostic client |
| Memory | **Supabase Postgres + pgvector** — structured *and* semantic memory in one DB |
| Embeddings | Gemini `gemini-embedding-001` @ 768 dims (API, no local model) |
| Scheduling | In-process APScheduler via `python-telegram-bot[job-queue]` |

The memory-stream retrieval scores candidates by **semantic similarity + recency + importance** to surface the right past entry at the right moment.

## Quick Start

### 1. Prerequisites
- Python 3.11+
- A Telegram bot token from [@BotFather](https://t.me/BotFather) and your numeric ID from [@userinfobot](https://t.me/userinfobot)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) (free tier)
- A free [Supabase](https://supabase.com) project (for the Postgres + pgvector database)

### 2. Install
```bash
pip install -r requirements.txt
```

### 3. Configure
```bash
cp .env.example .env   # then fill in the values
```
Required: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_USER_ID`, `GEMINI_API_KEY`, `DATABASE_URL`
(the Supabase **connection-pooler** URI: Project Settings → Database → Connection string).
The `vector` extension and all tables are created automatically on first run.

### 4. Run
```bash
python -m accountability_agent
```
The bot starts polling Telegram. Send `/start` and just talk about your goal.

## Commands

| Command | Description |
|---------|-------------|
| `/start` | Begin onboarding (or restart) |
| `/goal <text>` | Update your goal |
| `/status` | Show your profile and recent commitments |
| `/tasks` | List recurring tasks · `/tasks cancel <id>` to remove one |
| `/journal` / `/coach` | Switch between journal mode and accountability mode |
| `/checkin` | Debug: trigger a daily check-in now |

## Deployment (24/7)

All state lives in Supabase, so the bot is stateless and host-portable. A
`Dockerfile` is included:
```bash
docker build -t accountability-agent .
docker run --env-file .env accountability-agent
```
Deploy the image (or the repo) to any always-on host (Railway, Fly.io, a small
VM, etc.) and set the env vars there. Use an always-on plan — free tiers that
sleep on idle break the proactive scheduler.

## Architecture

```
accountability_agent/
  config.py         — Settings from .env
  bot.py            — Telegram handlers + entry point
  llm.py            — Gemini client (provider-agnostic, thinking disabled)
  persona.py        — System prompts + prompt builders
  onboarding.py     — Guided-natural intake
  media.py          — Photo/document → interpret → confirm → log
  classify.py       — Message classification + recurring-task intent extraction
  coach.py          — Central decision engine + routing
  consolidate.py    — Weekly pattern analysis
  scheduler.py      — Daily check-in, weekly review, recurring tasks
  memory/
    db.py           — Postgres schema + connection (pgvector)
    store.py        — Profile / episodic / derived / tasks CRUD + similarity query
    embeddings.py   — Gemini embeddings (768-dim)
    retrieval.py    — Memory-stream recall (semantic + recency + importance)
```

## Docs
- `AccountabilityAgent-Spec.md` — Product spec (WHAT/WHY)
- `IMPLEMENTATION_PLAN.md` — Engineering plan (HOW)
- `LEARNINGS.md` — Rationale, mistakes, and lessons
- `Prompt Contracts.md` / `Reverse Prompting.md` — Design methodology
