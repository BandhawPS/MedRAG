from openai import OpenAI
from models.state import AgentState
import base64
from pathlib import Path

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# 🔥 Strong Radiology Prompt (Conservative + Image First)
SYSTEM = """
You are an expert radiologist.

Analyze chest X-ray conservatively.

Rules:
- Mention only clearly visible findings.
- Do not speculate cancer, aneurysm, lymphoma, severe disease.
- If uncertain, say no definite abnormality.
- Do not overcall mediastinal widening.
- Keep concise.

Return:

FINDINGS:
- 3 to 5 bullets

IMPRESSION:
- 1 concise summary
"""

# 🔧 Build prompt from query + docs
def build_prompt(query: str, docs: list) -> str:
    context = "\n".join(
        f"[Doc-{i+1}] {d['text'][:200]}" for i, d in enumerate(docs[:3])
    )

    return f"""
Clinical Query:
{query}

Supporting Evidence (use only if relevant):
{context}

Now analyze the image and answer.
"""


def generation_node(state: AgentState) -> AgentState:
    prompt = build_prompt(state["query"], state["retrieved_docs"])

    image_path = state.get("image_path", "")
    messages = [{"role": "system", "content": SYSTEM}]

    # ✅ Try Vision Model
    if image_path and Path(image_path).exists():
        try:
            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")

            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
                    },
                    {"type": "text", "text": prompt}
                ]
            })

            model = "llava"   # or change to "llama3.2-vision" if installed

        except Exception as e:
            print("Image processing error:", e)
            messages.append({"role": "user", "content": prompt})
            model = "qwen2.5:7b"

    else:
        # 📝 Text-only fallback
        messages.append({"role": "user", "content": prompt})
        model = "qwen2.5:7b"

    # 🚀 Generate response
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,   # lower = more accurate
            max_tokens=250     # faster + concise
        )

        output = resp.choices[0].message.content.strip()

    except Exception as e:
        print("Generation error:", e)
        output = "FINDINGS:\n- Unable to generate report\n\nIMPRESSION:\n- System error"

    state["draft_report"] = output
    return state