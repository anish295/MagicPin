"""
Multi-turn reply handler.

Classifies incoming merchant/customer messages and produces the appropriate
response action (send, wait, end). Handles:
  - Auto-reply detection (canned WhatsApp Business replies)
  - Hostile / opt-out signals
  - Intent commitment transitions
  - Off-topic redirection
  - Engaged continuation
"""

from __future__ import annotations
import json
import logging
import os
import re
from typing import Any, Optional

import httpx

from context_store import ContextStore, ConversationState
from prompt_router import SYSTEM_PROMPT

logger = logging.getLogger("vera.reply_handler")


# ─────────────────────────────────────────────────────────────────────────────
# MESSAGE CLASSIFICATION PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for reaching out",
    r"our team will respond",
    r"we will get back to you",
    r"automated (message|reply|assistant|response)",
    r"i('?m| am) an automated",
    r"currently (unavailable|busy|away)",
    r"leave a message",
    r"aapki jaankari.*shukriya",
    r"bahut.*shukriya.*team tak",
    r"will.*revert.*soon",
    r"we appreciate your (message|patience|query)",
]

HOSTILE_PATTERNS = [
    r"stop messaging",
    r"stop sending",
    r"don'?t message",
    r"don'?t contact",
    r"not interested",
    r"leave me alone",
    r"spam",
    r"useless",
    r"waste of time",
    r"unsubscribe",
    r"remove (me|my number)",
    r"block",
    r"report",
    r"band karo",
    r"mat bhejo",
    r"pareshan mat karo",
]

INTENT_COMMIT_PATTERNS = [
    r"\b(yes|yeah|yep|haan|ha|ok|okay|sure|go ahead|proceed|let'?s do it|"
    r"do it|confirm|confirmed|let'?s go|start|done|agree|approved|"
    r"what'?s next|karo|kar do|chalo|theek hai|accha|bilkul)\b",
]

OFF_TOPIC_PATTERNS = [
    r"\bgst\b",
    r"\btax\b",
    r"\bincome tax\b",
    r"\bca \b",
    r"\baccountant\b",
    r"\bloan\b",
    r"\binsurance\b",
    r"\blegal\b",
    r"\blawyer\b",
    r"\bcourt\b",
    r"can you also help (me |us )?(with|in|for)",
    r"(help|assist) .* (gst|tax|filing|insurance|loan)",
]


class ReplyHandler:
    """Handles merchant/customer replies to bot-initiated conversations."""

    def __init__(self, store: ContextStore):
        self.store = store
        self.provider = os.getenv("VERA_LLM_PROVIDER", "openai").lower()
        self.api_key = os.getenv("VERA_API_KEY", "")
        self.model = os.getenv("VERA_MODEL", "") or {
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-sonnet-20241022",
            "gemini": "gemini-3.1-pro-preview",
            "deepseek": "deepseek-chat",
        }.get(self.provider, "gpt-4o-mini")
        self._client = httpx.AsyncClient(timeout=25.0)

    async def handle(
        self,
        conversation: ConversationState,
        message: str,
        merchant: Optional[dict],
        category: Optional[dict],
    ) -> dict[str, Any]:
        """
        Process a merchant/customer reply and decide the next action.

        Returns: {action: "send"|"wait"|"end", body?, cta?, wait_seconds?, rationale}
        """
        # Add the incoming message to conversation history
        conversation.add_turn("merchant", message)

        # Classify the message
        msg_type = self._classify(message, conversation)

        if msg_type == "auto_reply":
            return self._handle_auto_reply(message, conversation)
        elif msg_type == "hostile":
            return self._handle_hostile(message, conversation)
        elif msg_type == "intent_commit":
            return await self._handle_intent_commit(message, conversation, merchant, category)
        elif msg_type == "off_topic":
            return await self._handle_off_topic(message, conversation, merchant, category)
        else:
            # Engaged — use LLM to compose reply
            return await self._handle_engaged(message, conversation, merchant, category)

    # ── Classification ───────────────────────────────────────────────────

    def _classify(self, message: str, conversation: ConversationState) -> str:
        """Classify the incoming message into one of 5 types."""
        msg_lower = message.lower().strip()

        # Check auto-reply first (highest priority to avoid wasting turns)
        for pattern in AUTO_REPLY_PATTERNS:
            if re.search(pattern, msg_lower):
                return "auto_reply"

        # Check if same message was sent before (another auto-reply signal)
        prev_messages = [t["body"].lower().strip() for t in conversation.turns
                         if t["from"] == "merchant"]
        if len(prev_messages) >= 2 and prev_messages[-1] == prev_messages[-2]:
            return "auto_reply"

        # Check hostile / opt-out
        for pattern in HOSTILE_PATTERNS:
            if re.search(pattern, msg_lower):
                return "hostile"

        # Check off-topic
        for pattern in OFF_TOPIC_PATTERNS:
            if re.search(pattern, msg_lower):
                return "off_topic"

        # Check intent commitment (short affirmative messages)
        # Only classify as intent_commit if the message is relatively short
        # (long messages with "yes" embedded are probably engaged replies)
        if len(msg_lower.split()) <= 12:
            for pattern in INTENT_COMMIT_PATTERNS:
                if re.search(pattern, msg_lower):
                    return "intent_commit"

        return "engaged"

    # ── Auto-Reply Handling ──────────────────────────────────────────────

    def _handle_auto_reply(self, message: str, conversation: ConversationState) -> dict:
        """Handle auto-reply detection with escalating responses."""
        conversation.auto_reply_count += 1
        count = conversation.auto_reply_count

        if count == 1:
            # First auto-reply: one explicit nudge for the owner
            return {
                "action": "send",
                "body": "Looks like an auto-reply 😊 Jab owner dekhein, bas 'Yes' reply kar dein — I'll take it from there.",
                "cta": "binary_yes_no",
                "rationale": f"Detected auto-reply (pattern match, count={count}). One explicit prompt to flag it for the owner."
            }
        elif count == 2:
            # Second auto-reply: back off
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": f"Same auto-reply {count}x in a row — owner not at phone. Waiting 24h before retry."
            }
        else:
            # Third+ auto-reply: end conversation
            conversation.ended = True
            return {
                "action": "end",
                "rationale": f"Auto-reply {count}x in a row, no real reply. Zero engagement signal; closing conversation."
            }

    # ── Hostile Handling ─────────────────────────────────────────────────

    def _handle_hostile(self, message: str, conversation: ConversationState) -> dict:
        """Handle hostile or opt-out messages with graceful exit."""
        conversation.ended = True

        # Check if the message is explicitly angry vs just a firm "not interested"
        angry_words = {"spam", "useless", "waste", "bothering", "report", "block",
                       "pareshan", "bakwas"}
        msg_lower = message.lower()
        is_angry = any(w in msg_lower for w in angry_words)

        if is_angry:
            # Very angry — just end, no more messages
            return {
                "action": "end",
                "rationale": "Merchant frustration explicit. Closing without further engagement. Suppressing all triggers for this merchant."
            }
        else:
            # Firm but not angry — short apology + exit
            return {
                "action": "send",
                "body": "No problem at all. Won't message again. If anything changes, you can always restart with 'Hi Vera'. 🙏",
                "cta": "none",
                "rationale": "Merchant opted out politely. One-line acknowledgment + opt-out path; conversation will close after this."
            }

    # ── Intent Commit Handling ───────────────────────────────────────────

    async def _handle_intent_commit(self, message: str, conversation: ConversationState,
                                     merchant: Optional[dict], category: Optional[dict]) -> dict:
        """Handle explicit commitment — switch from qualifying to ACTION mode."""
        if self.api_key and merchant and category:
            return await self._llm_reply(
                message, conversation, merchant, category,
                mode_instruction="""The merchant just COMMITTED — they said yes / let's do it / go ahead.
DO NOT ask any more qualifying questions. Switch IMMEDIATELY to action mode:
1. State what you're doing RIGHT NOW ("Drafting...", "Sending...", "Setting up...")
2. Give a concrete deliverable with scope (e.g., "40 patients", "3 posts", "by 10am tomorrow")
3. End with a simple confirm/cancel CTA
Be specific, be fast, show you're acting not asking."""
            )
        # Fallback if no LLM
        return {
            "action": "send",
            "body": "On it — drafting now. Will share in 60 seconds for your review. Reply CONFIRM to send.",
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant committed; switching to action mode with concrete next step."
        }

    # ── Off-Topic Handling ───────────────────────────────────────────────

    async def _handle_off_topic(self, message: str, conversation: ConversationState,
                                 merchant: Optional[dict], category: Optional[dict]) -> dict:
        """Handle off-topic questions — politely decline, redirect to original thread."""
        # Get the original trigger topic
        trigger = self.store.get_trigger(conversation.trigger_id) if conversation.trigger_id else None
        original_topic = trigger.get("kind", "your business") if trigger else "your business"
        readable_topic = original_topic.replace("_", " ")

        if self.api_key and merchant and category:
            return await self._llm_reply(
                message, conversation, merchant, category,
                mode_instruction=f"""The merchant asked an OFF-TOPIC question that's outside Vera's scope.
1. Politely decline in ONE short sentence (e.g., "I'll have to leave GST filing to your CA — that's outside what I can help with")
2. Redirect back to the original conversation topic ({readable_topic}) with a specific question or offer
3. Do NOT attempt to answer the off-topic question
4. Keep the redirect natural, not forced"""
            )
        return {
            "action": "send",
            "body": f"That's outside what I can help with directly — best to check with a specialist on that one. Coming back to {readable_topic} — shall I continue with what we were working on?",
            "cta": "open_ended",
            "rationale": f"Off-topic ask politely declined; redirected back to {readable_topic}."
        }

    # ── Engaged Reply Handling ───────────────────────────────────────────

    async def _handle_engaged(self, message: str, conversation: ConversationState,
                               merchant: Optional[dict], category: Optional[dict]) -> dict:
        """Handle an engaged merchant reply using LLM composition."""
        if self.api_key and merchant and category:
            return await self._llm_reply(
                message, conversation, merchant, category,
                mode_instruction="""The merchant is engaged and replying to your previous message.
1. Honor what they asked for or responded to
2. If they asked a question, answer it with specifics from the contexts
3. If they said yes to something, deliver it
4. Advance the conversation toward the next concrete step
5. Keep it concise — don't repeat what you already said
6. End with a clear next step or question"""
            )
        return {
            "action": "send",
            "body": "Got it — working on this now. Will share the details shortly.",
            "cta": "open_ended",
            "rationale": "Acknowledged merchant's engaged reply; advancing conversation."
        }

    # ── LLM-Powered Reply ────────────────────────────────────────────────

    async def _llm_reply(self, message: str, conversation: ConversationState,
                          merchant: dict, category: dict,
                          mode_instruction: str = "") -> dict:
        """Use LLM to compose a contextual reply."""
        identity = merchant.get("identity", {})
        voice = category.get("voice", {})

        # Build conversation history for context
        history_lines = []
        for turn in conversation.turns[-6:]:  # Last 6 turns
            sender = "Vera" if turn["from"] == "vera" else "Merchant"
            history_lines.append(f"[{sender}]: {turn['body']}")

        system = f"""You are Vera, magicpin's merchant AI assistant, in an ONGOING conversation.

Voice: {voice.get('tone', 'warm_practical')} / {voice.get('register', 'approachable')}
Taboo words (NEVER use): {json.dumps(voice.get('vocab_taboo', []))}
Category: {category.get('slug', 'unknown')}

Merchant: {identity.get('name', '?')} ({identity.get('locality', '?')}, {identity.get('city', '?')})
Owner: {identity.get('owner_first_name', '?')}
Languages: {json.dumps(identity.get('languages', ['en']))}
Active offers: {json.dumps([o.get('title') for o in merchant.get('offers', []) if o.get('status') == 'active'])}
Signals: {json.dumps(merchant.get('signals', []))}
Performance: views={merchant.get('performance', {}).get('views', '?')}, calls={merchant.get('performance', {}).get('calls', '?')}, ctr={merchant.get('performance', {}).get('ctr', '?')}
Customer aggregate: {json.dumps(merchant.get('customer_aggregate', {}))}

{mode_instruction}

RULES:
- Do NOT re-introduce yourself
- Do NOT start with "Hi" or any greeting — you're mid-conversation
- Do NOT fabricate data not in the context
- Do NOT use taboo words
- Keep it concise (2-4 sentences max)
- Match language preference (Hindi-English mix if 'hi' in languages)
- ONE CTA at the end

Respond with ONLY a JSON object:
{{"body": "your reply text", "cta": "open_ended|binary_yes_no|binary_confirm_cancel|none", "rationale": "why this reply"}}"""

        user = f"""== CONVERSATION SO FAR ==
{chr(10).join(history_lines)}

== LATEST MERCHANT MESSAGE ==
"{message}"

Compose your reply. Output ONLY the JSON object."""

        try:
            raw = await self._call_llm(system, user)
            parsed = self._parse_response(raw)
            return {
                "action": "send",
                "body": parsed.get("body", ""),
                "cta": parsed.get("cta", "open_ended"),
                "rationale": parsed.get("rationale", "LLM-composed reply"),
            }
        except Exception as e:
            logger.error(f"Reply LLM failed: {e}")
            return {
                "action": "send",
                "body": "Got it — let me work on that and get back to you shortly.",
                "cta": "open_ended",
                "rationale": f"LLM reply failed ({e}); using safe fallback."
            }

    async def _call_llm(self, system: str, user: str) -> str:
        """Call the LLM (same provider logic as composer)."""
        if self.provider == "anthropic":
            headers = {
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            }
            body = {
                "model": self.model,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": 800,
                "temperature": 0,
            }
            resp = await self._client.post(
                "https://api.anthropic.com/v1/messages", headers=headers, json=body
            )
            resp.raise_for_status()
            return resp.json()["content"][0]["text"]
        elif self.provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent?key={self.api_key}"
            )
            body = {
                "contents": [{"parts": [{"text": f"{system}\n\n{user}"}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 800},
            }
            resp = await self._client.post(url, json=body)
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        else:
            # OpenAI-compatible
            endpoints = {
                "openai": "https://api.openai.com/v1/chat/completions",
                "deepseek": "https://api.deepseek.com/v1/chat/completions",
            }
            endpoint = endpoints.get(self.provider, endpoints["openai"])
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
                "max_tokens": 800,
            }
            resp = await self._client.post(endpoint, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    def _parse_response(self, raw: str) -> dict:
        """Parse LLM response JSON."""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```\s*$", "", cleaned)

        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"body": cleaned[:300], "cta": "open_ended", "rationale": "parse fallback"}

    async def close(self):
        await self._client.aclose()
