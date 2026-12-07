# Pehla Kadam Support Inbox Automation

Hybrid **Local ML + Confidence-Gated Groq LLM** pipeline for [support_messages_200.csv](support_messages_200.csv) following [reply_policy.txt](reply_policy.txt).

## Architecture
1. **Stage 1 — Local ML Router (`$0` / message):**
   - Trains a `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression` classifier on 24 manually labeled seed examples ([seed_labels.csv](seed_labels.csv), 3 per intent).
   - Strips greeting/urgency wrappers (`"Hello sir,"`, `"Urgent!!"`, `"pls"`, `"asap"`, etc.) before vectorizing.
   - Accepts the ML prediction **only** if `ml_confidence >= 0.65` **and** `max_cosine_similarity >= 0.70`.
2. **Stage 2 — Confidence-Gated Groq Fallback (`openai/gpt-oss-20b`):**
   - Low-confidence or unseen phrasings automatically fall back to Groq (`reasoning_effort="low"`, JSON mode) using `CLASSIFIER_SYSTEM_PROMPT` in [prompts.py](prompts.py).
3. **Stage 3 — Policy-Compliant Reply Drafter (`openai/gpt-oss-120b`):**
   - Drafts replies for 10 selected messages covering all 8 intents + Hinglish/English variants using `REPLY_SYSTEM_PROMPT` in [prompts.py](prompts.py), followed by deterministic checks (`< 60` words, no emojis, 1-line `stop_messages`).

## Files Produced
- [pehlakadam_sheet_output.csv](pehlakadam_sheet_output.csv) — Ready for Google Sheets (`message_id, intent, draft_reply`, with `draft_reply` populated only for the 10 selected messages).
- [workflow_audit_log.csv](workflow_audit_log.csv) — Per-message audit trail (route source, ML confidence, similarity, token counts).
- [draft_replies_10_review.csv](draft_replies_10_review.csv) — The 10 drafted replies with word counts and language tags.
- [cost_summary.json](cost_summary.json) — Measured token usage and cost-per-1,000 breakdown.

## How to Rerun
```bash
python workflow.py
```
Requires `GROQ_API_KEY` in `.env` and `pandas`, `scikit-learn`, `groq`, `python-dotenv`.

## How to Import Output into Google Sheets
1. Open Google Sheets -> **File -> Import -> Upload** -> select `pehlakadam_sheet_output.csv`.
2. Choose **Replace spreadsheet** and **Detect automatically** for separator.
3. Share with **Anyone with the link -> Viewer**.

## Measured Results & Cost Per 1,000 Messages
From the actual 200-message run (`cost_summary.json`):
- **Routing split:** **144 / 200 (72.0%)** handled locally by ML at `$0`; **56 / 200 (28.0%)** routed to Groq fallback (`openai/gpt-oss-20b`).
- **Groq published pricing:**
  - `openai/gpt-oss-20b`: `$0.17` / 1M input tokens, `$0.36` / 1M output tokens
  - `openai/gpt-oss-120b`: `$0.33` / 1M input tokens, `$0.71` / 1M output tokens
- **Measured tokens:**
  - Fallback classifier (56 calls): `25,749` input (`459.80`/call) + `1,454` output (`25.96`/call) = `$0.004901` for 200 messages.
  - Reply drafter (10 calls): `4,593` input (`459.30`/call) + `977` output (`97.70`/call) = `$0.002209` for 10 replies.
- **Cost per 1,000 messages:**
  - **Tagging only (Hybrid ML + Groq fallback at 28% fallback rate):** **`$0.0245` per 1,000 messages** (vs. `$0.0875` if 100% routed via Groq LLM — **72% savings**).
  - **Tagging + drafting replies for ALL 1,000 messages:** `$0.0245 + $0.2209` = **`$0.2454` per 1,000 messages**.
  - **Tagging + drafting replies for 5% (50 messages, matching 10/200 ratio):** **`$0.0356` per 1,000 messages**.

## What Broke & What Was Thrown Away (For Submission Notes)
1. **Pure 24-row TF-IDF without a confidence gate broke on unseen phrasings:** Without gating, unseen templates got misclassified (e.g., `"after certificate will companies call me"` -> `certificate_not_received`, `"audio missing in lesson 4"` -> `stop_messages`, `"unsubscribe me"` -> `course_access`). Adding both a probability threshold (`0.65`) and cosine similarity gate (`0.70`) eliminated those errors by routing unseen patterns to Groq.
2. **Low `max_tokens` (`120`) risked truncating reasoning models:** `openai/gpt-oss-20b` emits internal `reasoning_tokens` before JSON output. Testing a single call showed 30 reasoning tokens even on a 4-token JSON reply, so we added `reasoning_effort="low"` (cutting reasoning tokens from 30 to 12) and increased `max_tokens` to `512` / `800`.
3. **Discarded naive keyword rules:** Keyword matching failed on boundary traps like `"after certificate will companies call me"` (`job_guarantee_question`, not `certificate_not_received`) and `"paisa kat gaya but course nahi khula"` (`payment_failed`, not `course_access`).
