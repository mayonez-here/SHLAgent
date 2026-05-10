# SHL Assessment Recommender — Setup & Deployment Guide

## What's in this project

| File | Purpose |
|------|---------|
| `main.py` | FastAPI app — `/health` + `/chat` endpoints |
| `catalog.json` | 377 SHL assessments parsed from the product catalog |
| `eval.py` | Evaluation harness (schema, catalog, Recall@10, behavior probes) |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | For containerised deployment |
| `render.yaml` | One-click Render deployment config |

---

## Local Setup (5 minutes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...

# 3. Run the server
uvicorn main:app --reload

# 4. Test health
curl http://localhost:8000/health
# → {"status":"ok"}

# 5. Test chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"I need an assessment"}]}'
```

---

## Deploy to Render (free tier, ~2 min cold start)

1. Push this folder to a **GitHub repo**
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your repo
4. Render auto-detects `render.yaml` — click **Deploy**
5. In the Render dashboard → Environment → add `ANTHROPIC_API_KEY=sk-ant-...`
6. Your public URL will be: `https://shl-assessment-recommender.onrender.com`

> **Cold start note:** Free Render services sleep after 15 min inactivity.  
> First `/health` call may take up to 2 minutes to wake up. This is expected by the evaluator.

---

## Running the Evaluator

```bash
# Against local server
python eval.py --url http://localhost:8000

# Against deployed server
python eval.py --url https://your-service.onrender.com
```

The evaluator checks:
- **Schema compliance** — every response has `reply`, `recommendations`, `end_of_conversation`
- **Catalog-only** — no hallucinated assessment names or URLs
- **Recall@10** — relevant assessments appear in top-10 recommendations
- **Behavior probes** — off-topic refusal, vague clarification, refinement, comparison

---

## API Reference

### GET /health
```json
{"status": "ok"}
```

### POST /chat
**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer, mid-level"},
    {"role": "assistant", "content": "What specific skills matter most?"},
    {"role": "user", "content": "Spring Boot and REST APIs"}
  ]
}
```

**Response:**
```json
{
  "reply": "Here are 5 assessments for a mid-level Java/Spring developer.",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

**test_type codes:**
| Code | Meaning |
|------|---------|
| K | Knowledge & Skills |
| P | Personality & Behavior |
| A | Ability & Aptitude |
| S | Simulations |
| B | Biodata & Situational Judgment |
| C | Competencies |
| D | Development & 360 |

---

## LLM Used
Claude Sonnet 4 (`claude-sonnet-4-20250514`) via Anthropic API

## Design Notes
- **Stateless:** full conversation history is passed on every request
- **Catalog grounding:** all 377 assessments are embedded in the system prompt; the LLM can only reference them
- **Hallucination guard:** `parse_llm_response()` validates every URL against the catalog and drops any that don't match
- **Turn cap:** enforced at 8 turns; a system note forces final recommendations at turn 8
- **No vector DB needed:** catalog is small enough (377 items) to fit in a single prompt (~40k tokens)
