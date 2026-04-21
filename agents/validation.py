# agents/validation.py
import json
import anthropic
from sentence_transformers import SentenceTransformer, util
from models.state import AgentState

sim_model = SentenceTransformer("all-MiniLM-L6-v2")
client = anthropic.Anthropic()

FACTUALITY_SYSTEM = """You are a medical fact-checking AI. Evaluate radiology reports for factual consistency with evidence.
Respond ONLY with valid JSON in this exact format:
{"score": 0.85, "issues": ["issue1", "issue2"]}
Score ranges: 0.0 (completely fabricated) to 1.0 (perfectly grounded).
Score above 0.65 = acceptable. Be strict about unsupported claims."""


def validation_node(state: AgentState) -> AgentState:
    draft = state["draft_report"]
    docs = state["retrieved_docs"]

    # Stage 1: semantic similarity using lightweight model
    try:
        report_emb = sim_model.encode(draft)
        doc_embs = sim_model.encode([d["text"] for d in docs])
        sim_score = float(util.cos_sim(report_emb, doc_embs).max())
    except Exception:
        sim_score = 0.5

    # Stage 2: LLM factuality check via Claude
    context = "\n".join(d["text"] for d in docs[:3])
    llm_score = 0.5
    issues = []
    try:
        resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            system=FACTUALITY_SYSTEM,
            messages=[{
                "role": "user",
                "content": f"Report:\n{draft[:1000]}\n\nEvidence:\n{context[:1000]}"
            }],
        )
        raw = resp.content[0].text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        result = json.loads(raw)
        llm_score = float(result.get("score", 0.5))
        issues = result.get("issues", [])
    except Exception as e:
        print(f"Validation LLM error: {e}")
        llm_score = 0.6
        issues = []

    combined = (sim_score * 0.4) + (llm_score * 0.6)
    state["factuality_score"] = round(min(combined, 1.0), 3)
    state["validation_passed"] = state["factuality_score"] >= 0.65
    state["validation_issues"] = issues
    return state