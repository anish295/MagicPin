# Vera Bot — magicpin AI Challenge Submission

## Approach

### Architecture: 4-Context Composition Framework

Every message is composed from exactly 4 context layers:

```
compose(category, merchant, trigger, customer?) → message
```

The bot implements a **deterministic context resolution chain**:

```
trigger_id → trigger.merchant_id → merchant.category_slug → category
           → trigger.customer_id → customer (if present)
```

No context is assumed — every piece of data is explicitly resolved from the versioned context store.

### Key Components

| Module | Purpose |
|--------|---------|
| `bot.py` | FastAPI server — all 5 endpoints |
| `context_store.py` | Versioned in-memory store with suppression + conversation tracking |
| `composer.py` | LLM-powered message composer with multi-provider support |
| `prompt_router.py` | Trigger-kind → specialized prompt template routing |
| `reply_handler.py` | Multi-turn handler: auto-reply detection, intent transitions, hostile exits |
| `models.py` | Pydantic schemas matching the judge contract |

### Trigger-Kind Prompt Routing

Different trigger kinds get different prompt instructions:
- **research_digest**: Source-citation framing, peer vocabulary, digest cross-referencing
- **recall_due**: Customer-facing, slot offering, language preference matching
- **perf_dip**: Data-anchored diagnosis, seasonal reframe when appropriate
- **supply_alert**: Urgency framing, batch number specificity, end-to-end workflow offer
- **ipl_match_today**: Data-informed tactical advice (Saturday ≠ weeknight)
- 20+ more kinds, each with specialized instructions

### Reply Handler: 5-Type Classification

Incoming merchant messages are classified into:
1. **Auto-reply** → Escalating response (nudge → wait 24h → end)
2. **Hostile/opt-out** → Graceful exit (angry = silent end; firm = short apology)
3. **Intent commit** → Immediate action mode (no more qualifying questions)
4. **Off-topic** → Polite decline + redirect to original thread
5. **Engaged** → LLM-composed contextual continuation

### Post-LLM Validation

Every composed message passes through validation:
- Category voice taboo enforcement (removes forbidden words)
- send_as correction (customer-scoped triggers → merchant_on_behalf)
- CTA shape validation
- Empty body fallback
- Anti-repetition check

## Setup

```bash
pip install -r requirements.txt
```

## Configuration

Set environment variables:

```bash
# Required
export VERA_API_KEY=your-api-key-here

# Optional (defaults shown)
export VERA_LLM_PROVIDER=openai     # or: anthropic, gemini, deepseek
export VERA_MODEL=gpt-4o-mini       # provider-specific default used if empty
export VERA_TEAM_NAME="Vera Bot"
export VERA_CONTACT_EMAIL="team@example.com"
```

On Windows:
```cmd
set VERA_API_KEY=your-api-key-here
set VERA_LLM_PROVIDER=openai
```

Or create a `.env` file in the project directory with these variables.

## Running

```bash
# Start the bot
python bot.py

# Or with uvicorn directly
uvicorn bot:app --host 0.0.0.0 --port 8080
```

## Testing with the Judge Simulator

```bash
# In another terminal
python judge_simulator.py
```

## Tradeoffs

1. **In-memory storage**: Simple and sufficient for the test window (60 simulated minutes). A production system would use Redis.
2. **Single LLM call per composition**: Balances quality vs latency. A more sophisticated approach could use retrieval over digest items before composing.
3. **Pattern-based auto-reply detection**: Covers the common WhatsApp Business canned replies. A production system would use a classifier trained on real auto-reply data.
4. **Temperature 0**: Ensures determinism as required by the spec. Slightly reduces creative variation but maximizes consistency.

## What Additional Context Would Help Most

1. **Real merchant reply patterns** — the biggest gap is knowing what Indian merchants actually type back (abbreviations, mixed-script, voice-to-text artifacts).
2. **Offer source of truth** — knowing which offers are actually redeemable vs display-only would change how we reference them.
3. **Conversion data** — which messages actually drove merchant action (replied, approved, renewed) would let us optimize the prompt templates empirically.
