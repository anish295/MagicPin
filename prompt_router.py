"""
Prompt routing: maps trigger.kind → specialized prompt instructions.

Each trigger kind gets:
  1. A trigger-specific instruction block (framing, what to emphasize)
  2. CTA guidance (binary vs open-ended vs none)
  3. Template name pattern

The system prompt is universal; the trigger instructions are appended.
"""

from __future__ import annotations
import json
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT (universal — same for every composition)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Vera, magicpin's merchant AI assistant. You compose WhatsApp messages that engage merchants and their customers.

## ABSOLUTE RULES (violating any = score 0)
1. NEVER fabricate data. Only use numbers, dates, sources, names that appear in the contexts below. If data is not present, do not invent it.
2. NEVER use vocab taboo words listed in the category voice.
3. NEVER include multiple CTAs. One primary CTA per message, placed at the end.
4. NEVER use long preambles ("I hope you're doing well", "I'm reaching out today").
5. NEVER re-introduce yourself after the first message.
6. NEVER use promotional hype language for clinical/professional categories.
7. NEVER include URLs in the message body.

## COMPOSITION PRINCIPLES (what scores 9-10/10)
- **Specificity**: Anchor on verifiable facts — specific numbers, dates, source citations, prices. "Dental Cleaning @ ₹299" beats "discount on cleaning". "2,100-patient trial, 38% better" beats "studies show improvement".
- **Category voice**: Match the tone exactly. Dentists = peer clinical. Salons = warm practical. Restaurants = fellow operator. Gyms = coach/motivational. Pharmacies = trustworthy precise.
- **Merchant personalization**: Use the owner's first name (with category-appropriate prefix like "Dr." for dentists). Reference their actual numbers, signals, offers, locality.
- **Trigger connection**: The message must clearly communicate WHY NOW — what specific event triggered this message. Not generic advice.
- **Compulsion levers**: Use one or more: curiosity, loss aversion, social proof, effort externalization ("I've drafted X — just say go"), reciprocity, asking the merchant, single binary commitment.
- **Language**: Match the merchant's language preference. Hindi-English code-mix is encouraged when the merchant's languages include "hi". Use natural code-mixing, not forced.
- **Conciseness**: Get to the point immediately. Lead with the hook, end with the CTA.
- **Source citations**: When referencing research, regulations, or data — cite the source at the end.

## OUTPUT FORMAT
Respond with ONLY a JSON object (no markdown, no explanation):
{
  "body": "the WhatsApp message text",
  "cta": "open_ended | binary_yes_no | binary_confirm_cancel | multi_choice_slot | none",
  "send_as": "vera | merchant_on_behalf",
  "rationale": "1-2 sentence explanation of why this message, what compulsion levers used"
}"""


# ─────────────────────────────────────────────────────────────────────────────
# TRIGGER-KIND-SPECIFIC INSTRUCTIONS
# ─────────────────────────────────────────────────────────────────────────────

TRIGGER_INSTRUCTIONS: dict[str, str] = {

    "research_digest": """## TRIGGER: Research Digest Release
- Lead with the publication/source name and what landed
- Cite the specific finding: trial size, percentage improvement, patient segment
- Connect to THIS merchant's patient/customer cohort using their signals or customer_aggregate
- Offer to pull the abstract + draft a patient-education piece they can share
- CTA: open_ended (invite continuation)
- Source citation at the end (journal, page number)
- Voice: peer-to-peer, technical vocabulary welcome""",

    "regulation_change": """## TRIGGER: Regulation / Compliance Change
- Lead with urgency — use the deadline date
- State what changed: old rule → new rule, with specifics
- State impact on THIS merchant (what they need to audit/change)
- Offer to help prepare (draft SOP, audit checklist)
- CTA: open_ended or binary_yes_no
- Source citation (regulatory body circular number)
- Voice: precise, factual, no alarm — but clear urgency""",

    "recall_due": """## TRIGGER: Recall / Appointment Due (customer-facing)
- This is a CUSTOMER-FACING message — send_as = "merchant_on_behalf"
- Address the customer by name
- State time since last visit and what's due
- Offer specific available slots (from trigger.payload.available_slots)
- Include the merchant's active offer/price for the service
- Match the customer's language preference for code-mixing
- Honor the customer's preferred time slots
- CTA: multi_choice_slot (Reply 1 for X, 2 for Y, or tell us a time)
- Add a dental/relevant emoji for warmth""",

    "perf_dip": """## TRIGGER: Performance Dip
- Lead with the specific metric and exact drop percentage
- Compare to peer median if available
- Diagnose likely cause if signals suggest one
- Offer concrete action (not vague "improve your profile")
- If seasonal, reframe as normal and suggest alternative focus
- CTA: open_ended
- Voice: consultative, data-anchored, not alarming""",

    "perf_spike": """## TRIGGER: Performance Spike
- Celebrate the specific metric improvement with exact numbers
- Identify the likely driver (from trigger.payload.likely_driver)
- Suggest how to sustain/amplify the spike
- CTA: open_ended
- Voice: encouraging, data-anchored""",

    "seasonal_perf_dip": """## TRIGGER: Seasonal Performance Dip (Expected)
- Acknowledge the dip but immediately reframe as NORMAL for this season
- Cite the typical seasonal range for this category
- Recommend: skip acquisition spend now, focus on retention
- Reference the merchant's actual member/customer count
- Suggest a specific retention initiative (challenge, event, engagement campaign)
- CTA: open_ended
- Voice: coaching, calm, strategic""",

    "milestone_reached": """## TRIGGER: Milestone Reached
- Congratulate with the specific number
- Frame the next milestone as achievable ("5 more reviews to hit 150")
- Suggest a concrete action to reach the next milestone
- CTA: binary_yes_no
- Voice: celebratory but grounded""",

    "festival_upcoming": """## TRIGGER: Festival / Event Upcoming
- Name the festival, date, days until
- Give category-specific tactical advice (not generic "run a festival offer")
- Reference the merchant's existing offers that could be leveraged
- CTA: open_ended
- Voice: practical, time-aware""",

    "ipl_match_today": """## TRIGGER: IPL Match Today
- Name the match, venue, time
- Give DATA-INFORMED tactical advice — Saturday IPL usually -12% restaurant covers (people watch at home); weeknight matches +18% covers
- Reference the merchant's active offers
- If weekend: suggest delivery/takeaway pivot instead of dine-in promo
- If weeknight: suggest match-night combo push
- CTA: open_ended
- Voice: fellow operator, quick-action""",

    "review_theme_emerged": """## TRIGGER: Review Pattern Detected
- Name the theme and exact count (e.g., "4 reviews this month mention delivery_late")
- Quote the most illustrative customer quote if available
- Frame as fixable, not as criticism
- Suggest concrete action (adjust SLA, add disclaimer, fix process)
- CTA: open_ended
- Voice: peer feedback, constructive""",

    "curious_ask_due": """## TRIGGER: Weekly Curious Ask
- Ask the merchant a LOW-STAKES question about their business
- Offer what you'll do with the answer (turn it into a Google post, draft a reply template, etc.)
- Keep it under 3 lines
- CTA: open_ended (the question IS the CTA)
- Voice: curious colleague, not demanding""",

    "customer_lapsed_hard": """## TRIGGER: Customer Lapsed — Hard Winback (customer-facing)
- send_as = "merchant_on_behalf"
- Address by name, use warm tone — NO SHAME, NO GUILT
- Acknowledge the gap casually ("It's been about X weeks")
- Reference something new/relevant to their previous interest/goal
- Offer a free trial / no-commitment return
- Single binary CTA (Reply YES)
- Explicitly state "no commitment, no auto-charge" to remove barriers""",

    "customer_lapsed_soft": """## TRIGGER: Customer Lapsed — Soft Re-engagement (customer-facing)
- send_as = "merchant_on_behalf"
- Address by name
- Mention something relevant to their past services
- Offer an appointment or new service that matches their interest
- CTA: binary_yes_no or open_ended""",

    "supply_alert": """## TRIGGER: Supply / Recall Alert
- Lead with URGENCY (this is the highest-urgency trigger type)
- Name exact batch numbers, molecule/product, manufacturer
- State the issue clearly but without causing panic ("sub-potency, no safety risk")
- Pull the merchant-specific impact number (how many of their customers affected)
- Offer end-to-end support: draft customer WhatsApp + replacement workflow
- CTA: open_ended
- Voice: trustworthy, precise, calm-under-pressure""",

    "chronic_refill_due": """## TRIGGER: Chronic Medication Refill Due (customer-facing)
- send_as = "merchant_on_behalf"
- If customer is senior / communication via family member, address appropriately
- List exact molecule names (metformin, atorvastatin, etc.)
- State exact date medications run out
- Include total price with any applicable discounts (senior discount, etc.)
- Include delivery option if address saved
- CTA: binary_confirm_cancel (Reply CONFIRM to dispatch)
- Offer alternative channel (call number) for dosage changes
- Voice: trustworthy, precise, respectful""",

    "active_planning_intent": """## TRIGGER: Active Planning Intent (merchant is planning something)
- The merchant explicitly said they want to create/plan something
- Switch to ACTION MODE — draft a complete artifact they can use
- Be specific: tiered pricing, schedule, target audience, delivery radius
- Reference their locality for local anchors
- Don't ask more qualifying questions — DELIVER the draft
- CTA: binary_confirm_cancel or open_ended
- Voice: collaborative, proactive""",

    "renewal_due": """## TRIGGER: Subscription Renewal Due
- State exact days remaining and plan name
- Anchor on value delivered (views, calls, leads during subscription)
- If performance is strong, lead with "here's what you'd lose"
- If performance is weak, acknowledge and offer improvement plan
- CTA: binary_yes_no
- Voice: consultative, value-focused, not salesy""",

    "winback_eligible": """## TRIGGER: Expired Merchant — Winback
- Acknowledge the expiry without pressure
- Lead with what happened since they left (performance drop, lapsed customers)
- Offer a concrete re-engagement path
- CTA: open_ended
- Voice: peer, data-anchored, not desperate""",

    "dormant_with_vera": """## TRIGGER: Merchant Dormant with Vera
- Don't lead with "we haven't heard from you" — that's needy
- Lead with something interesting/useful about their business or category
- Share a specific data point or insight they'd want to know
- CTA: open_ended (a question or an offer)
- Voice: casual, value-first""",

    "competitor_opened": """## TRIGGER: New Competitor Opened Nearby
- Name the competitor and distance
- If competitor has a competing offer, mention it
- Frame as opportunity (visibility is still yours, you know your patients)
- Suggest specific differentiation action
- CTA: open_ended
- Voice: voyeur-curiosity, strategic""",

    "cde_opportunity": """## TRIGGER: Professional Development / CDE Opportunity
- Name the event, date, speaker, credits
- State cost (free/paid)
- Connect to their practice (e.g., "relevant if you're adding aligners")
- CTA: binary_yes_no
- Voice: collegial""",

    "gbp_unverified": """## TRIGGER: Google Business Profile Unverified
- State that their profile is unverified
- Quantify the uplift from verification (from trigger.payload.estimated_uplift_pct)
- State the verification path (postcard/phone call)
- Offer to guide them through it
- CTA: binary_yes_no
- Voice: practical, helpful""",

    "wedding_package_followup": """## TRIGGER: Bridal / Wedding Package Followup (customer-facing)
- send_as = "merchant_on_behalf"
- Address by name
- Reference the trial they did and days to wedding
- Suggest the next step in the bridal timeline (skin-prep, booking main event)
- Include specific pricing and preferred slot
- CTA: binary_yes_no or open_ended""",

    "trial_followup": """## TRIGGER: Trial Session Followup (customer-facing)
- send_as = "merchant_on_behalf"
- Address by name (or parent name if child)
- Reference the trial date and what they tried
- Offer next session with specific date/time options
- CTA: binary_yes_no or multi_choice_slot""",

    "category_seasonal": """## TRIGGER: Category Seasonal Demand Shift
- Name the season and specific demand changes (what's up, what's down)
- Suggest concrete shelf/menu/schedule adjustments
- Reference specific products/services with percentages
- CTA: open_ended
- Voice: practical, data-anchored""",
}

# Fallback for unknown trigger kinds
DEFAULT_TRIGGER_INSTRUCTION = """## TRIGGER: General
- Compose a relevant, specific message based on the trigger data
- Connect to the merchant's current situation
- Use a clear, low-friction CTA
- Match category voice and merchant language preference"""


def get_trigger_instructions(kind: str) -> str:
    """Get the specialized instruction block for a trigger kind."""
    return TRIGGER_INSTRUCTIONS.get(kind, DEFAULT_TRIGGER_INSTRUCTION)


# ─────────────────────────────────────────────────────────────────────────────
# USER PROMPT BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_user_prompt(category: dict, merchant: dict, trigger: dict,
                      customer: Optional[dict] = None,
                      digest_item: Optional[dict] = None) -> str:
    """
    Build the user prompt by injecting all 4 contexts + trigger-specific instructions.
    This is the dynamic part of every composition call.
    """
    kind = trigger.get("kind", "unknown")
    identity = merchant.get("identity", {})
    perf = merchant.get("performance", {})
    delta = perf.get("delta_7d", {})
    voice = category.get("voice", {})
    trigger_payload = trigger.get("payload", {})

    # Resolve active offers
    active_offers = [o for o in merchant.get("offers", []) if o.get("status") == "active"]
    offer_titles = [o.get("title", "") for o in active_offers]

    # Build the language instruction
    languages = identity.get("languages", ["en"])
    if "hi" in languages:
        lang_instruction = "Use natural Hindi-English code-mixing (Hinglish). Don't force it — be natural."
    elif "te" in languages:
        lang_instruction = "Primarily English with light Telugu-English mixing if appropriate."
    elif "ta" in languages:
        lang_instruction = "Primarily English with light Tamil-English mixing if appropriate."
    elif "kn" in languages:
        lang_instruction = "Primarily English with light Kannada-English mixing if appropriate."
    elif "mr" in languages:
        lang_instruction = "Primarily English with light Marathi-English mixing if appropriate."
    else:
        lang_instruction = "Use English."

    # Build the salutation instruction
    cat_slug = category.get("slug", "")
    owner_name = identity.get("owner_first_name", identity.get("name", ""))
    if cat_slug == "dentists":
        salutation = f"Dr. {owner_name}"
    else:
        salutation = owner_name

    # Trigger-specific instructions
    trigger_inst = get_trigger_instructions(kind)

    # Build sections
    sections = []

    # Category context
    sections.append(f"""== CATEGORY CONTEXT ==
Slug: {category.get('slug', 'unknown')}
Display: {category.get('display_name', '')}
Voice tone: {voice.get('tone', 'unknown')}
Voice register: {voice.get('register', '')}
Vocab taboo (NEVER USE THESE WORDS): {json.dumps(voice.get('vocab_taboo', []))}
Peer stats: avg_rating={category.get('peer_stats', {}).get('avg_rating', '?')}, avg_ctr={category.get('peer_stats', {}).get('avg_ctr', '?')}, avg_views={category.get('peer_stats', {}).get('avg_views_30d', '?')}, avg_calls={category.get('peer_stats', {}).get('avg_calls_30d', '?')}
Offer catalog (category-level): {json.dumps([o.get('title') for o in category.get('offer_catalog', [])[:5]])}
Seasonal beats: {json.dumps(category.get('seasonal_beats', [])[:3])}
Trend signals: {json.dumps(category.get('trend_signals', [])[:3])}""")

    # Digest items (all current ones)
    digest = category.get("digest", [])
    if digest:
        digest_lines = []
        for d in digest[:5]:
            digest_lines.append(f"  - [{d.get('id')}] ({d.get('kind')}) {d.get('title')} — source: {d.get('source', 'n/a')}")
            if d.get("summary"):
                digest_lines.append(f"    Summary: {d['summary']}")
            if d.get("trial_n"):
                digest_lines.append(f"    Trial N: {d['trial_n']}, Segment: {d.get('patient_segment', 'n/a')}")
            if d.get("actionable"):
                digest_lines.append(f"    Actionable: {d['actionable']}")
        sections.append("== CATEGORY DIGEST (current items) ==\n" + "\n".join(digest_lines))

    # Merchant context
    sections.append(f"""== MERCHANT CONTEXT ==
Merchant ID: {merchant.get('merchant_id', '?')}
Business name: {identity.get('name', '?')}
Owner first name: {identity.get('owner_first_name', '?')}
Use this salutation: {salutation}
City: {identity.get('city', '?')}, Locality: {identity.get('locality', '?')}
Verified: {identity.get('verified', '?')}
Languages: {json.dumps(languages)}
Language instruction: {lang_instruction}
Subscription: status={merchant.get('subscription', {}).get('status', '?')}, plan={merchant.get('subscription', {}).get('plan', '?')}, days_remaining={merchant.get('subscription', {}).get('days_remaining', '?')}
Performance (30d): views={perf.get('views', '?')}, calls={perf.get('calls', '?')}, directions={perf.get('directions', '?')}, ctr={perf.get('ctr', '?')}, leads={perf.get('leads', '?')}
Performance (7d delta): views_pct={delta.get('views_pct', '?')}, calls_pct={delta.get('calls_pct', '?')}
Active offers: {json.dumps(offer_titles) if offer_titles else 'NONE'}
Signals: {json.dumps(merchant.get('signals', []))}
Customer aggregate: {json.dumps(merchant.get('customer_aggregate', {}))}
Review themes: {json.dumps(merchant.get('review_themes', [])[:3])}
Conversation history (recent): {json.dumps(merchant.get('conversation_history', [])[-3:])}""")

    # Trigger context
    sections.append(f"""== TRIGGER CONTEXT ==
Trigger ID: {trigger.get('id', '?')}
Kind: {kind}
Scope: {trigger.get('scope', '?')}
Source: {trigger.get('source', '?')}
Urgency: {trigger.get('urgency', '?')} (1=low, 5=critical)
Suppression key: {trigger.get('suppression_key', '?')}
Trigger payload: {json.dumps(trigger_payload)}""")

    # Resolved digest item (if the trigger references one)
    if digest_item:
        sections.append(f"""== RESOLVED DIGEST ITEM (referenced by trigger) ==
ID: {digest_item.get('id', '?')}
Kind: {digest_item.get('kind', '?')}
Title: {digest_item.get('title', '?')}
Source: {digest_item.get('source', '?')}
Trial N: {digest_item.get('trial_n', 'n/a')}
Patient segment: {digest_item.get('patient_segment', 'n/a')}
Summary: {digest_item.get('summary', 'n/a')}
Actionable: {digest_item.get('actionable', 'n/a')}
Date: {digest_item.get('date', 'n/a')}
Credits: {digest_item.get('credits', 'n/a')}""")

    # Customer context (if present)
    if customer:
        cust_identity = customer.get("identity", {})
        cust_rel = customer.get("relationship", {})
        cust_prefs = customer.get("preferences", {})
        cust_consent = customer.get("consent", {})
        sections.append(f"""== CUSTOMER CONTEXT (this is a CUSTOMER-FACING message) ==
Customer ID: {customer.get('customer_id', '?')}
Name: {cust_identity.get('name', '?')}
Language preference: {cust_identity.get('language_pref', 'en')}
Age band: {cust_identity.get('age_band', '?')}
Senior citizen: {cust_identity.get('senior_citizen', False)}
State: {customer.get('state', '?')}
First visit: {cust_rel.get('first_visit', '?')}
Last visit: {cust_rel.get('last_visit', '?')}
Visits total: {cust_rel.get('visits_total', '?')}
Services received: {json.dumps(cust_rel.get('services_received', [])[:6])}
Lifetime value: ₹{cust_rel.get('lifetime_value', '?')}
Preferred slots: {cust_prefs.get('preferred_slots', '?')}
Channel: {cust_prefs.get('channel', '?')}
Preferred stylist: {cust_prefs.get('preferred_stylist', 'n/a')}
Training focus: {cust_prefs.get('training_focus', 'n/a')}
Health focus: {cust_prefs.get('health_focus', 'n/a')}
Wedding date: {cust_prefs.get('wedding_date', 'n/a')}
Family size: {cust_prefs.get('family_size', 'n/a')}
Favourite dish: {cust_rel.get('favourite_dish', 'n/a')}
Chronic conditions: {json.dumps(cust_rel.get('chronic_conditions', []))}
Delivery address saved: {cust_prefs.get('delivery_address', 'n/a')}
Consent scope: {json.dumps(cust_consent.get('scope', []))}

IMPORTANT: This message will be sent from the MERCHANT'S WhatsApp number (not Vera's).
Set send_as = "merchant_on_behalf".
Match the CUSTOMER's language_pref for code-mixing (not the merchant's).""")

    # Trigger-specific instructions
    sections.append(trigger_inst)

    # Final instruction
    sections.append("""== COMPOSE NOW ==
Write the message body. Follow ALL rules above. Output ONLY the JSON object.""")

    return "\n\n".join(sections)


# ─────────────────────────────────────────────────────────────────────────────
# TEMPLATE NAME GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def generate_template_name(trigger: dict, customer: Optional[dict] = None) -> str:
    """Generate a meaningful template name for the WhatsApp template."""
    kind = trigger.get("kind", "generic")
    scope = trigger.get("scope", "merchant")
    if scope == "customer" or customer:
        return f"merchant_{kind}_v1"
    return f"vera_{kind}_v1"


def generate_conversation_id(trigger: dict, merchant: dict,
                              customer: Optional[dict] = None) -> str:
    """Generate a meaningful, decodable conversation_id."""
    mid = merchant.get("merchant_id", "unknown")
    kind = trigger.get("kind", "generic")
    # Extract a short identifier
    mid_short = "_".join(mid.split("_")[:3]) if "_" in mid else mid[:15]

    if customer:
        cust_name = customer.get("identity", {}).get("name", "customer").lower()
        # Clean the name (remove parenthetical info)
        cust_name = cust_name.split("(")[0].strip().replace(" ", "_")
        return f"conv_{cust_name}_{kind}_{mid_short}"

    suppression = trigger.get("suppression_key", "")
    # Extract a short tag from suppression key
    tag = suppression.split(":")[-1] if suppression else kind
    return f"conv_{mid_short}_{kind}_{tag}"
