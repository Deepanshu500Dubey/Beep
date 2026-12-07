"""
Pehla Kadam Support Inbox Automation (Hybrid ML + Confidence-Gated Groq LLM)

Pipeline:
1. Train a lightweight TF-IDF + LogisticRegression classifier on seed_labels.csv (24 rows).
2. Route every incoming message in support_messages_200.csv:
   - If ML confidence >= CONFIDENCE_THRESHOLD and max cosine similarity >= MIN_SIMILARITY:
     tag locally at $0 API cost.
   - Otherwise: fall back to Groq LLM classifier (openai/gpt-oss-20b) with boundary rules.
3. Draft policy-compliant replies for 10 selected messages (covering all 8 intents)
   using Groq LLM (openai/gpt-oss-120b) and validate word count / emoji / policy rules.
4. Export pehlakadam_sheet_output.csv (message_id, intent, draft_reply) for Google Sheets,
   workflow_audit_log.csv, and cost_summary.json.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from prompts import (
    ALLOWED_INTENTS,
    CLASSIFIER_SYSTEM_PROMPT,
    CLASSIFIER_USER_TEMPLATE,
    REPLY_SYSTEM_PROMPT,
    REPLY_USER_TEMPLATE,
)

# ---------------------------------------------------------------------------
# Configuration (easy to tweak live)
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.65
MIN_SIMILARITY = 0.70

FALLBACK_MODEL = "openai/gpt-oss-20b"
REPLY_MODEL = "openai/gpt-oss-120b"

# Groq published pricing ($ per 1M tokens)
PRICING_PER_1M = {
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
}

# 10 messages chosen across all 8 intents + Hinglish/English + policy edge cases
SELECTED_10_IDS = [
    "M010",  # payment_failed (Hinglish)
    "M018",  # payment_failed (English)
    "M012",  # refund_request (Hinglish, 3 days ago)
    "M005",  # certificate_not_received (Hinglish)
    "M006",  # login_issue (Hinglish)
    "M061",  # course_access (English)
    "M001",  # price_question (Hinglish, Rs 249 course)
    "M024",  # price_question (Hinglish, Rs 1499 Data Analytics Pro + EMI)
    "M002",  # job_guarantee_question (English)
    "M028",  # stop_messages (short STOP)
]

BASE_DIR = Path(__file__).resolve().parent


def clean_for_ml(text: str) -> str:
    """Strip common WhatsApp greeting/urgency wrappers to expose core intent text for ML."""
    s = str(text).lower().strip()
    s = re.sub(
        r"^(hi,|hello sir,|hello|bhai|sir|urgent!!|please help\.|pls reply)\s*",
        "",
        s,
    )
    s = re.sub(r"\s*(asap|pls|thanks|!!|\?)+$", "", s).strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_json_response(raw_text: str) -> Dict:
    """Extract JSON object from LLM response, tolerating optional markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def has_emoji(text: str) -> bool:
    """Check if text contains common Unicode emoji / pictograph characters."""
    emoji_pattern = re.compile(
        "[\U0001F300-\U0001FAFF\u2600-\u27BF]",
        flags=re.UNICODE,
    )
    return bool(emoji_pattern.search(text))


def train_local_classifier(
    seed_df: pd.DataFrame,
) -> Tuple[TfidfVectorizer, LogisticRegression, object]:
    """Train TF-IDF + LogisticRegression on the manually labeled seed set."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_train = vectorizer.fit_transform(seed_df["message"].apply(clean_for_ml))
    clf = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
    clf.fit(X_train, seed_df["intent"])
    return vectorizer, clf, X_train


def classify_with_groq(client: Groq, message: str) -> Tuple[str, int, int]:
    """Fallback classification using Groq LLM."""
    resp = client.chat.completions.create(
        model=FALLBACK_MODEL,
        temperature=0.0,
        max_tokens=512,
        reasoning_effort="low",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": CLASSIFIER_USER_TEMPLATE.format(message=message)},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    parsed = parse_json_response(content)
    intent = parsed.get("intent", "").strip()
    if intent not in ALLOWED_INTENTS:
        raise ValueError(f"Invalid intent returned by Groq: {intent!r} for {message!r}")

    usage = resp.usage
    return intent, int(usage.prompt_tokens), int(usage.completion_tokens)


def draft_reply_with_groq(
    client: Groq, intent: str, message: str
) -> Tuple[str, str, int, int]:
    """Generate a policy-compliant draft reply using Groq LLM."""
    resp = client.chat.completions.create(
        model=REPLY_MODEL,
        temperature=0.2,
        max_tokens=800,
        reasoning_effort="low",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": REPLY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": REPLY_USER_TEMPLATE.format(intent=intent, message=message),
            },
        ],
    )
    content = resp.choices[0].message.content or "{}"
    parsed = parse_json_response(content)
    reply = " ".join(str(parsed.get("draft_reply", "")).split())
    lang = str(parsed.get("language", "unknown")).strip().lower()
    usage = resp.usage
    return reply, lang, int(usage.prompt_tokens), int(usage.completion_tokens)


def compute_token_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = PRICING_PER_1M[model]
    return (prompt_tokens * rates["input"] + completion_tokens * rates["output"]) / 1_000_000


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found in .env or environment.")

    client = Groq(api_key=api_key)

    seed_df = pd.read_csv(BASE_DIR / "seed_labels.csv")
    messages_df = pd.read_csv(BASE_DIR / "support_messages_200.csv")

    # 1. Train local ML classifier
    vectorizer, clf, X_train = train_local_classifier(seed_df)

    # 2. Score all messages locally first
    X_all = vectorizer.transform(messages_df["message"].apply(clean_for_ml))
    probs = clf.predict_proba(X_all)
    ml_preds = clf.classes_[probs.argmax(axis=1)]
    ml_confs = probs.max(axis=1)
    max_sims = cosine_similarity(X_all, X_train).max(axis=1)

    audit_rows: List[Dict] = []
    fallback_prompt_tokens = 0
    fallback_completion_tokens = 0
    ml_count = 0
    llm_count = 0

    for idx, row in messages_df.iterrows():
        msg_id = row["message_id"]
        msg = row["message"]
        ml_pred = str(ml_preds[idx])
        ml_conf = float(ml_confs[idx])
        max_sim = float(max_sims[idx])

        if ml_conf >= CONFIDENCE_THRESHOLD and max_sim >= MIN_SIMILARITY:
            final_intent = ml_pred
            route_source = "local_ml"
            p_tok, c_tok = 0, 0
            ml_count += 1
        else:
            final_intent, p_tok, c_tok = classify_with_groq(client, msg)
            route_source = "groq_fallback"
            fallback_prompt_tokens += p_tok
            fallback_completion_tokens += c_tok
            llm_count += 1

        audit_rows.append(
            {
                "message_id": msg_id,
                "received_at": row["received_at"],
                "message": msg,
                "intent": final_intent,
                "route_source": route_source,
                "ml_pred": ml_pred,
                "ml_conf": round(ml_conf, 4),
                "max_sim": round(max_sim, 4),
                "cls_prompt_tokens": p_tok,
                "cls_completion_tokens": c_tok,
            }
        )

    audit_df = pd.DataFrame(audit_rows)

    # 3. Draft replies for the 10 selected messages
    draft_map: Dict[str, str] = {}
    reply_logs: List[Dict] = []
    reply_prompt_tokens = 0
    reply_completion_tokens = 0

    selected_rows = audit_df[audit_df["message_id"].isin(SELECTED_10_IDS)].copy()
    # Keep deterministic order matching SELECTED_10_IDS
    order_index = {mid: i for i, mid in enumerate(SELECTED_10_IDS)}
    selected_rows["order"] = selected_rows["message_id"].map(order_index)
    selected_rows = selected_rows.sort_values("order")

    for _, row in selected_rows.iterrows():
        msg_id = row["message_id"]
        intent = row["intent"]
        msg = row["message"]

        reply, lang, p_tok, c_tok = draft_reply_with_groq(client, intent, msg)
        reply_prompt_tokens += p_tok
        reply_completion_tokens += c_tok

        word_count = len(reply.split())
        emoji_flag = has_emoji(reply)
        line_count = len(reply.splitlines())

        if word_count >= 60:
            print(f"[WARN] {msg_id} reply >= 60 words ({word_count}): {reply}")
        if emoji_flag:
            print(f"[WARN] {msg_id} reply contains emoji: {reply}")
        if intent == "stop_messages" and line_count != 1:
            print(f"[WARN] {msg_id} stop_messages reply not 1 line: {reply}")

        draft_map[msg_id] = reply
        reply_logs.append(
            {
                "message_id": msg_id,
                "intent": intent,
                "language": lang,
                "word_count": word_count,
                "has_emoji": emoji_flag,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "message": msg,
                "draft_reply": reply,
            }
        )

    # 4. Build exact Google Sheet output (message_id, intent, draft_reply)
    sheet_df = pd.DataFrame(
        {
            "message_id": audit_df["message_id"],
            "intent": audit_df["intent"],
            "draft_reply": audit_df["message_id"].map(lambda mid: draft_map.get(mid, "")),
        }
    )

    sheet_df.to_csv(BASE_DIR / "pehlakadam_sheet_output.csv", index=False)
    audit_df.to_csv(BASE_DIR / "workflow_audit_log.csv", index=False)
    pd.DataFrame(reply_logs).to_csv(BASE_DIR / "draft_replies_10_review.csv", index=False)

    # 5. Compute exact cost summary & scale to 1,000 messages
    total_msgs = len(audit_df)
    fallback_rate = llm_count / total_msgs
    cls_cost_200 = compute_token_cost(
        FALLBACK_MODEL, fallback_prompt_tokens, fallback_completion_tokens
    )
    reply_cost_10 = compute_token_cost(
        REPLY_MODEL, reply_prompt_tokens, reply_completion_tokens
    )

    avg_cls_prompt = fallback_prompt_tokens / llm_count if llm_count else 0.0
    avg_cls_completion = fallback_completion_tokens / llm_count if llm_count else 0.0
    avg_reply_prompt = reply_prompt_tokens / len(reply_logs) if reply_logs else 0.0
    avg_reply_completion = reply_completion_tokens / len(reply_logs) if reply_logs else 0.0

    # Per 1,000 messages:
    # A) Tagging only (with observed fallback rate)
    cls_cost_per_1k = cls_cost_200 * (1000 / total_msgs)
    # B) Tagging + drafting replies for all 1,000 messages
    reply_cost_per_1k_all = reply_cost_10 * (1000 / len(reply_logs))
    total_cost_per_1k_with_replies = cls_cost_per_1k + reply_cost_per_1k_all
    # C) Pure LLM tagging baseline (if 100% went to LLM without ML router)
    pure_llm_cls_per_1k = (
        compute_token_cost(FALLBACK_MODEL, avg_cls_prompt * 1000, avg_cls_completion * 1000)
    )

    summary = {
        "total_messages": total_msgs,
        "local_ml_count": ml_count,
        "groq_fallback_count": llm_count,
        "local_ml_pct": round(ml_count / total_msgs * 100, 2),
        "groq_fallback_pct": round(fallback_rate * 100, 2),
        "fallback_model": FALLBACK_MODEL,
        "reply_model": REPLY_MODEL,
        "measured_fallback_prompt_tokens": fallback_prompt_tokens,
        "measured_fallback_completion_tokens": fallback_completion_tokens,
        "avg_fallback_prompt_tokens_per_call": round(avg_cls_prompt, 2),
        "avg_fallback_completion_tokens_per_call": round(avg_cls_completion, 2),
        "measured_reply_prompt_tokens_10": reply_prompt_tokens,
        "measured_reply_completion_tokens_10": reply_completion_tokens,
        "avg_reply_prompt_tokens_per_call": round(avg_reply_prompt, 2),
        "avg_reply_completion_tokens_per_call": round(avg_reply_completion, 2),
        "actual_run_cost_usd_200_tag_plus_10_replies": round(cls_cost_200 + reply_cost_10, 6),
        "cost_per_1000_tagging_only_hybrid_usd": round(cls_cost_per_1k, 6),
        "cost_per_1000_tagging_only_pure_llm_usd": round(pure_llm_cls_per_1k, 6),
        "cost_per_1000_tagging_plus_all_replies_usd": round(
            total_cost_per_1k_with_replies, 6
        ),
        "routing_savings_pct": round((1 - fallback_rate) * 100, 2),
    }

    with open(BASE_DIR / "cost_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== WORKFLOW COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
