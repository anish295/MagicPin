"""
LLM-powered message composer.

Supports multiple LLM providers via environment variables:
  VERA_LLM_PROVIDER = "openai" | "anthropic" | "gemini" | "deepseek"
  VERA_API_KEY       = your API key
  VERA_MODEL         = model name (optional, has sensible defaults)

Uses httpx for async HTTP calls to LLM APIs.
"""

from __future__ import annotations
import json
import logging
import os
import re
from typing import Any, Optional

import httpx

from prompt_router import (
    SYSTEM_PROMPT,
    build_user_prompt,
    generate_template_name,
    generate_conversation_id,
)
from context_store import ContextStore

logger = logging.getLogger("vera.composer")

# ─────────────────────────────────────────────────────────────────────────────
# LLM PROVIDER CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "gemini": "gemini-3.1-pro-preview",
    "deepseek": "deepseek-chat",
}

LLM_ENDPOINTS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
}


class MessageComposer:
    """Composes messages by calling an LLM with the 4-context framework."""

    def __init__(self, store: ContextStore):
        self.store = store
        self.provider = os.getenv("VERA_LLM_PROVIDER", "openai").lower()
        self.api_key = os.getenv("VERA_API_KEY", "")
        self.model = os.getenv("VERA_MODEL", "") or DEFAULT_MODELS.get(self.provider, "gpt-4o-mini")
        self._client = httpx.AsyncClient(timeout=28.0)  # Stay within 30s budget

    # ── Public API ───────────────────────────────────────────────────────

    async def compose(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: Optional[dict] = None,
    ) -> dict[str, Any]:
        """
        Compose a message from the 4 contexts.
        Returns a dict with: body, cta, send_as, suppression_key, rationale,
                             template_name, template_params, conversation_id.
        """
        # Cross-reference digest item if trigger payload references one
        digest_item = None
        trigger_payload = trigger.get("payload", {})
        top_item_id = trigger_payload.get("top_item_id") or trigger_payload.get("digest_item_id")
        if top_item_id:
            digest_item = self.store.resolve_digest_item(category, top_item_id)

        # Build prompts
        system = SYSTEM_PROMPT
        user = build_user_prompt(category, merchant, trigger, customer, digest_item)

        # Call LLM
        raw_response = await self._call_llm(system, user)

        # Parse response
        result = self._parse_response(raw_response)

        # Validate and fix
        result = self._validate(result, category, trigger, merchant, customer)

        # Add metadata
        result["template_name"] = generate_template_name(trigger, customer)
        result["conversation_id"] = generate_conversation_id(trigger, merchant, customer)
        result["suppression_key"] = trigger.get("suppression_key", "")
        result["merchant_id"] = merchant.get("merchant_id", "")
        result["customer_id"] = customer.get("customer_id") if customer else None
        result["trigger_id"] = trigger.get("id", "")

        # Generate template_params from body
        result["template_params"] = self._extract_template_params(
            result["body"], merchant, trigger, customer
        )

        return result

    # ── LLM Call ─────────────────────────────────────────────────────────

    async def _call_llm(self, system: str, user: str) -> str:
        """Call the configured LLM provider and return the raw text response."""
        if not self.api_key:
            logger.warning("No VERA_API_KEY set — using fallback composer")
            return self._fallback_compose(user)

        try:
            if self.provider == "anthropic":
                return await self._call_anthropic(system, user)
            elif self.provider == "gemini":
                return await self._call_gemini(system, user)
            else:
                # OpenAI-compatible (openai, deepseek, etc.)
                return await self._call_openai_compatible(system, user)
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return self._fallback_compose(user)

    async def _call_openai_compatible(self, system: str, user: str) -> str:
        endpoint = LLM_ENDPOINTS.get(self.provider, LLM_ENDPOINTS["openai"])
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 1200,
        }
        resp = await self._client.post(endpoint, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    async def _call_anthropic(self, system: str, user: str) -> str:
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        body = {
            "model": self.model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": 1200,
            "temperature": 0,
        }
        resp = await self._client.post(
            "https://api.anthropic.com/v1/messages", headers=headers, json=body
        )
        resp.raise_for_status()
        data = resp.json()
        return data["content"][0]["text"]

    async def _call_gemini(self, system: str, user: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        body = {
            "contents": [{"parts": [{"text": f"{system}\n\n{user}"}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 1200},
        }
        resp = await self._client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    # ── Response Parsing ─────────────────────────────────────────────────

    def _parse_response(self, raw: str) -> dict:
        """Parse the LLM JSON response, handling markdown fences and partial JSON."""
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            # Remove ```json ... ``` wrapping
            cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```\s*$", "", cleaned)

        # Find the JSON object
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            logger.warning("No JSON found in LLM response")
            return {
                "body": cleaned[:500] if cleaned else "Hi, checking in on your business.",
                "cta": "open_ended",
                "send_as": "vera",
                "rationale": "LLM response parsing failed — used raw text",
            }

        try:
            data = json.loads(match.group())
            return {
                "body": data.get("body", ""),
                "cta": data.get("cta", "open_ended"),
                "send_as": data.get("send_as", "vera"),
                "rationale": data.get("rationale", ""),
            }
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error: {e}")
            return {
                "body": cleaned[:500],
                "cta": "open_ended",
                "send_as": "vera",
                "rationale": "JSON parsing failed",
            }

    # ── Validation ───────────────────────────────────────────────────────

    def _validate(self, result: dict, category: dict, trigger: dict,
                  merchant: dict, customer: Optional[dict]) -> dict:
        """Post-LLM validation: enforce rules that the LLM might miss."""
        body = result.get("body", "")
        voice = category.get("voice", {})

        # Check for taboo words
        taboos = voice.get("vocab_taboo", [])
        body_lower = body.lower()
        for taboo in taboos:
            if taboo.lower() in body_lower:
                # Remove the taboo word
                body = re.sub(re.escape(taboo), "", body, flags=re.IGNORECASE)
                logger.warning(f"Removed taboo word: {taboo}")

        # Enforce send_as based on trigger scope
        if trigger.get("scope") == "customer" or customer:
            result["send_as"] = "merchant_on_behalf"
        else:
            result["send_as"] = "vera"

        # Ensure body is not empty
        if not body.strip():
            owner = merchant.get("identity", {}).get("owner_first_name", "there")
            body = f"Hi {owner}, checking in — want to see how your profile is performing this week?"
            result["rationale"] = "Fallback: LLM produced empty body"

        # Validate CTA
        valid_ctas = {"open_ended", "binary_yes_no", "binary_confirm_cancel",
                      "multi_choice_slot", "none"}
        if result.get("cta") not in valid_ctas:
            result["cta"] = "open_ended"

        result["body"] = body.strip()
        return result

    # ── Template Params ──────────────────────────────────────────────────

    def _extract_template_params(self, body: str, merchant: dict,
                                  trigger: dict, customer: Optional[dict]) -> list[str]:
        """Extract key parameters for WhatsApp template filling."""
        params = []
        identity = merchant.get("identity", {})

        # Param 1: recipient name
        if customer:
            params.append(customer.get("identity", {}).get("name", "Customer"))
        else:
            cat_slug = merchant.get("category_slug", "")
            owner = identity.get("owner_first_name", identity.get("name", ""))
            if cat_slug == "dentists":
                params.append(f"Dr. {owner}")
            else:
                params.append(owner)

        # Param 2: main content (first sentence after salutation)
        sentences = body.split(".")
        if len(sentences) > 1:
            # Skip the salutation, get the meat
            params.append(sentences[0].strip()[:200])
        else:
            params.append(body[:200])

        # Param 3: CTA portion (last sentence)
        if len(sentences) > 1:
            params.append(sentences[-1].strip()[:200])
        else:
            params.append("")

        return params

    # ── Fallback (no LLM key) ────────────────────────────────────────────

    def _fallback_compose(self, user_prompt: str) -> str:
        """Template-based fallback when no LLM API key is configured."""
        # Extract key info from the user prompt to compose a basic message
        # This is a bare-minimum fallback — real scoring needs an LLM
        return json.dumps({
            "body": "Hi, I noticed some updates relevant to your business. Would you like me to share the details?",
            "cta": "open_ended",
            "send_as": "vera",
            "rationale": "Fallback composition — no LLM API key configured"
        })

    # ── Cleanup ──────────────────────────────────────────────────────────

    async def close(self):
        await self._client.aclose()
