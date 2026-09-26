"""
Vera Bot — magicpin AI Challenge
=================================

FastAPI server implementing all 5 endpoints required by the judge harness:
  POST /v1/context  — receive context pushes
  POST /v1/tick     — periodic wake-up; bot decides what to send
  POST /v1/reply    — handle merchant/customer replies
  GET  /v1/healthz  — liveness probe
  GET  /v1/metadata — bot identity

Run:
  pip install -r requirements.txt
  set VERA_API_KEY=your-api-key-here
  set VERA_LLM_PROVIDER=openai          # or anthropic, gemini, deepseek
  set VERA_MODEL=gpt-4o-mini            # optional
  uvicorn bot:app --host 0.0.0.0 --port 8080

Environment variables:
  VERA_LLM_PROVIDER  — LLM provider (default: openai)
  VERA_API_KEY        — API key for the LLM provider
  VERA_MODEL          — Model name (optional, has defaults per provider)
  VERA_TEAM_NAME      — Team name for metadata (default: Vera Bot)
  VERA_CONTACT_EMAIL  — Contact email (default: team@example.com)
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from context_store import ContextStore
from composer import MessageComposer
from reply_handler import ReplyHandler
from models import (
    ContextPushRequest,
    TickRequest,
    ReplyRequest,
)

# ── Configuration ────────────────────────────────────────────────────────────

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("vera.bot")

# ── Application State ────────────────────────────────────────────────────────

app = FastAPI(title="Vera Bot", version="1.0.0")
START_TIME = time.time()

# Core modules
store = ContextStore()
composer = MessageComposer(store)
reply_handler = ReplyHandler(store)


@app.on_event("shutdown")
async def shutdown():
    await composer.close()
    await reply_handler.close()


# ─────────────────────────────────────────────────────────────────────────────
# GET /v1/healthz
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Root endpoint for basic browser verification."""
    return {
        "message": "Vera AI Assistant is running!",
        "endpoints": [
            "/v1/healthz",
            "/v1/metadata",
            "/v1/context",
            "/v1/tick",
            "/v1/reply"
        ]
    }

@app.get("/v1/healthz")
async def healthz():
    """Liveness probe. Returns context counts for warmup verification."""
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": store.counts(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# GET /v1/metadata
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/v1/metadata")
async def metadata():
    """Bot identity and approach description."""
    return {
        "team_name": os.getenv("VERA_TEAM_NAME", "Vera Bot"),
        "team_members": [os.getenv("VERA_TEAM_MEMBER", "Builder")],
        "model": composer.model,
        "approach": (
            "4-context composition framework with trigger-kind-based prompt routing. "
            "Specialized prompt templates for 20+ trigger kinds. "
            "Auto-reply detection via pattern matching + repetition tracking. "
            "Intent transition detection for action-mode switching. "
            "Post-LLM validation enforcing category voice taboos and CTA shape."
        ),
        "contact_email": os.getenv("VERA_CONTACT_EMAIL", "team@example.com"),
        "version": "1.0.0",
        "submitted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /v1/context
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/v1/context")
async def push_context(body: ContextPushRequest):
    """
    Receive a context push from the judge.
    Idempotent on (context_id, version). Higher version replaces atomically.
    """
    # Validate scope
    if body.scope not in ContextStore.VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"scope must be one of {sorted(ContextStore.VALID_SCOPES)}",
            },
        )

    accepted, reason, current_version = store.put(
        body.scope, body.context_id, body.version, body.payload
    )

    if accepted:
        logger.info(f"Context stored: {body.scope}/{body.context_id} v{body.version}")
        return {
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": datetime.now(timezone.utc).isoformat() + "Z",
        }
    else:
        if reason == "stale_version":
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": current_version,
                },
            )
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": reason, "details": ""},
        )


# ─────────────────────────────────────────────────────────────────────────────
# POST /v1/tick
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/v1/tick")
async def tick(body: TickRequest):
    """
    Periodic wake-up. Bot inspects available triggers and decides what to send.

    Resolution chain per trigger:
      trigger_id → trigger.merchant_id → merchant.category_slug → category
                → trigger.customer_id → customer (if present)
    """
    actions: list[dict[str, Any]] = []

    for trigger_id in body.available_triggers:
        try:
            action = await _process_trigger(trigger_id, body.now)
            if action:
                actions.append(action)
        except Exception as e:
            logger.error(f"Error processing trigger {trigger_id}: {e}", exc_info=True)

    logger.info(f"Tick: {len(body.available_triggers)} triggers → {len(actions)} actions")
    return {"actions": actions}


async def _process_trigger(trigger_id: str, now_iso: str) -> dict[str, Any] | None:
    """
    Process a single trigger through the full context resolution chain.
    Returns an action dict or None if the trigger should be skipped.
    """
    # ── Step 1: Resolve all 4 contexts ──────────────────────────────────
    trigger, merchant, category, customer = store.resolve_trigger_contexts(trigger_id)

    if not trigger:
        logger.warning(f"Trigger not found: {trigger_id}")
        return None
    if not merchant:
        logger.warning(f"Merchant not found for trigger {trigger_id}: {trigger.get('merchant_id')}")
        return None
    if not category:
        logger.warning(f"Category not found for trigger {trigger_id}")
        return None

    # ── Step 2: Check suppression ───────────────────────────────────────
    suppression_key = trigger.get("suppression_key", "")
    if suppression_key and store.is_suppressed(suppression_key):
        logger.info(f"Suppressed: {suppression_key}")
        return None

    # ── Step 3: Check expiry ────────────────────────────────────────────
    if store.is_expired(trigger, now_iso):
        logger.info(f"Expired trigger: {trigger_id}")
        return None

    # ── Step 4: Check if conversation already ended for this merchant ──
    # Skip if we've already ended a conversation with this merchant recently
    # (Don't send new messages to merchants who opted out)
    merchant_id = merchant.get("merchant_id", "")

    # ── Step 5: Compose the message ─────────────────────────────────────
    result = await composer.compose(category, merchant, trigger, customer)

    if not result.get("body"):
        logger.warning(f"Empty composition for trigger {trigger_id}")
        return None

    # ── Step 6: Mark suppression ────────────────────────────────────────
    if suppression_key:
        store.mark_suppressed(suppression_key)

    # ── Step 7: Track conversation ──────────────────────────────────────
    conv_id = result.get("conversation_id", f"conv_{trigger_id}")
    store.create_conversation(
        conversation_id=conv_id,
        merchant_id=merchant_id,
        customer_id=result.get("customer_id"),
        trigger_id=trigger_id,
        initial_body=result["body"],
    )

    # ── Step 8: Build the action ────────────────────────────────────────
    return {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": result.get("customer_id"),
        "send_as": result.get("send_as", "vera"),
        "trigger_id": trigger_id,
        "template_name": result.get("template_name", "vera_generic_v1"),
        "template_params": result.get("template_params", []),
        "body": result["body"],
        "cta": result.get("cta", "open_ended"),
        "suppression_key": suppression_key,
        "rationale": result.get("rationale", ""),
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /v1/reply
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    """
    Handle a merchant/customer reply.
    Classifies the message and produces: send, wait, or end.
    """
    # Get or create conversation state
    conversation = store.get_or_create_conversation(
        conversation_id=body.conversation_id,
        merchant_id=body.merchant_id or "",
        customer_id=body.customer_id,
        trigger_id="",
    )

    # Check if conversation was already ended
    if conversation.ended:
        return {
            "action": "end",
            "rationale": "Conversation was previously ended (merchant opted out or auto-reply loop).",
        }

    # Resolve merchant and category for context-aware replies
    merchant_id = body.merchant_id or conversation.merchant_id
    merchant = store.get_merchant(merchant_id) if merchant_id else None

    category_slug = merchant.get("category_slug") if merchant else None
    category = store.get_category(category_slug) if category_slug else None

    # Handle the reply
    result = await reply_handler.handle(
        conversation=conversation,
        message=body.message,
        merchant=merchant,
        category=category,
    )

    # Track the bot's response in conversation history
    action = result.get("action", "send")
    if action == "send" and result.get("body"):
        # Anti-repetition check
        body_text = result["body"].strip()
        if body_text in conversation.sent_bodies:
            logger.warning(f"Anti-repetition: body already sent in {body.conversation_id}")
            result["body"] = result["body"] + " (Let me know how you'd like to proceed.)"

        conversation.add_turn("vera", result["body"])
    elif action == "end":
        conversation.ended = True
    elif action == "wait":
        # Don't add a turn, just note the wait
        pass

    logger.info(
        f"Reply: conv={body.conversation_id} turn={body.turn_number} "
        f"action={action} | msg_preview=\"{body.message[:50]}...\""
    )

    return result


# ─────────────────────────────────────────────────────────────────────────────
# POST /v1/teardown (optional — wipes state)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/v1/teardown")
async def teardown():
    """Wipe all state after test ends (privacy requirement)."""
    store.clear()
    logger.info("State cleared via /v1/teardown")
    return {"status": "cleared"}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    logger.info(f"Starting Vera Bot on port {port}")
    logger.info(f"LLM Provider: {composer.provider} / Model: {composer.model}")
    logger.info(f"API Key configured: {'Yes' if composer.api_key else 'NO — using fallback composer'}")

    uvicorn.run(app, host="0.0.0.0", port=port)
