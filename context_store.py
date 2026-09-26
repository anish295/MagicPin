"""
Versioned in-memory context store.

Handles idempotent upserts, version conflict detection, suppression tracking,
and conversation state management.
"""

from __future__ import annotations
import threading
from datetime import datetime, timezone
from typing import Any, Optional


class ContextStore:
    """Thread-safe, versioned context store keyed by (scope, context_id)."""

    VALID_SCOPES = {"category", "merchant", "customer", "trigger"}

    def __init__(self):
        self._lock = threading.Lock()
        # (scope, context_id) -> {"version": int, "payload": dict}
        self._store: dict[tuple[str, str], dict[str, Any]] = {}
        # suppression_key -> True (already fired)
        self._suppressed: set[str] = set()
        # conversation_id -> ConversationState
        self._conversations: dict[str, ConversationState] = {}

    # ── Context CRUD ─────────────────────────────────────────────────────

    def put(self, scope: str, context_id: str, version: int, payload: dict
            ) -> tuple[bool, Optional[str], Optional[int]]:
        """
        Store a context. Returns (accepted, reason, current_version).
        Idempotent on (context_id, version).
        """
        if scope not in self.VALID_SCOPES:
            return False, "invalid_scope", None

        key = (scope, context_id)
        with self._lock:
            existing = self._store.get(key)
            if existing and existing["version"] >= version:
                return False, "stale_version", existing["version"]
            self._store[key] = {"version": version, "payload": payload}
            return True, None, version

    def get(self, scope: str, context_id: str) -> Optional[dict]:
        """Get the payload for a (scope, context_id) pair."""
        key = (scope, context_id)
        entry = self._store.get(key)
        return entry["payload"] if entry else None

    def get_version(self, scope: str, context_id: str) -> Optional[int]:
        """Get the current version for a (scope, context_id) pair."""
        key = (scope, context_id)
        entry = self._store.get(key)
        return entry["version"] if entry else None

    def counts(self) -> dict[str, int]:
        """Return count of stored contexts per scope, for /v1/healthz."""
        result = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
        for (scope, _) in self._store:
            if scope in result:
                result[scope] += 1
        return result

    # ── Trigger resolution ───────────────────────────────────────────────

    def get_trigger(self, trigger_id: str) -> Optional[dict]:
        """Get a trigger's payload by its context_id."""
        return self.get("trigger", trigger_id)

    def get_merchant(self, merchant_id: str) -> Optional[dict]:
        """Get a merchant's payload by merchant_id."""
        return self.get("merchant", merchant_id)

    def get_category(self, slug: str) -> Optional[dict]:
        """Get a category's payload by slug."""
        return self.get("category", slug)

    def get_customer(self, customer_id: str) -> Optional[dict]:
        """Get a customer's payload by customer_id."""
        return self.get("customer", customer_id)

    def resolve_trigger_contexts(self, trigger_id: str
                                  ) -> tuple[Optional[dict], Optional[dict],
                                             Optional[dict], Optional[dict]]:
        """
        Full context resolution chain:
        trigger_id -> trigger -> merchant_id -> merchant -> category_slug -> category
                             -> customer_id -> customer (if present)

        Returns (trigger, merchant, category, customer) — any can be None.
        """
        trigger = self.get_trigger(trigger_id)
        if not trigger:
            return None, None, None, None

        merchant_id = trigger.get("merchant_id")
        merchant = self.get_merchant(merchant_id) if merchant_id else None

        category_slug = merchant.get("category_slug") if merchant else trigger.get("payload", {}).get("category")
        category = self.get_category(category_slug) if category_slug else None

        customer_id = trigger.get("customer_id")
        customer = self.get_customer(customer_id) if customer_id else None

        return trigger, merchant, category, customer

    # ── Digest cross-reference ───────────────────────────────────────────

    def resolve_digest_item(self, category: dict, item_id: str) -> Optional[dict]:
        """Look up a specific digest item by ID from a category's digest list."""
        if not category or not item_id:
            return None
        for item in category.get("digest", []):
            if item.get("id") == item_id:
                return item
        return None

    # ── Suppression ──────────────────────────────────────────────────────

    def is_suppressed(self, key: str) -> bool:
        """Check if a suppression key has been used."""
        return key in self._suppressed

    def mark_suppressed(self, key: str):
        """Mark a suppression key as used."""
        self._suppressed.add(key)

    # ── Conversations ────────────────────────────────────────────────────

    def get_conversation(self, conversation_id: str) -> Optional["ConversationState"]:
        return self._conversations.get(conversation_id)

    def create_conversation(self, conversation_id: str, merchant_id: str,
                            customer_id: Optional[str], trigger_id: str,
                            initial_body: str) -> "ConversationState":
        conv = ConversationState(
            conversation_id=conversation_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            trigger_id=trigger_id,
        )
        conv.add_turn("vera", initial_body)
        self._conversations[conversation_id] = conv
        return conv

    def get_or_create_conversation(self, conversation_id: str,
                                   merchant_id: str = "",
                                   customer_id: Optional[str] = None,
                                   trigger_id: str = "") -> "ConversationState":
        if conversation_id in self._conversations:
            return self._conversations[conversation_id]
        conv = ConversationState(
            conversation_id=conversation_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            trigger_id=trigger_id,
        )
        self._conversations[conversation_id] = conv
        return conv

    # ── Expiry check ─────────────────────────────────────────────────────

    @staticmethod
    def is_expired(trigger: dict, now_iso: str) -> bool:
        """Check if a trigger has expired relative to `now`."""
        expires_at = trigger.get("expires_at")
        if not expires_at:
            return False
        try:
            exp = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            now = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
            return now > exp
        except (ValueError, TypeError):
            return False

    # ── State reset ──────────────────────────────────────────────────────

    def clear(self):
        """Wipe all state (for /v1/teardown)."""
        with self._lock:
            self._store.clear()
            self._suppressed.clear()
            self._conversations.clear()


class ConversationState:
    """Tracks the state of a single conversation."""

    def __init__(self, conversation_id: str, merchant_id: str,
                 customer_id: Optional[str], trigger_id: str):
        self.conversation_id = conversation_id
        self.merchant_id = merchant_id
        self.customer_id = customer_id
        self.trigger_id = trigger_id
        self.turns: list[dict[str, str]] = []
        self.auto_reply_count: int = 0
        self.ended: bool = False
        self.sent_bodies: set[str] = set()  # for anti-repetition

    def add_turn(self, sender: str, body: str):
        self.turns.append({
            "from": sender,
            "body": body,
            "ts": datetime.now(timezone.utc).isoformat()
        })
        if sender == "vera":
            self.sent_bodies.add(body.strip())

    def last_bot_body(self) -> Optional[str]:
        for turn in reversed(self.turns):
            if turn["from"] == "vera":
                return turn["body"]
        return None

    def turn_count(self) -> int:
        return len(self.turns)
