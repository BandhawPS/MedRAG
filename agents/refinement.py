# agents/refinement.py
import anthropic
from models.state import AgentState

client = anthropic.Anthropic()

REFINE_SYSTEM = """You are an expert radiologist. Refine the provided draft radiology report into a final, polished clinical document.
Structure it with these exact sections (use ALL CAPS headers):
TECHNIQUE:
CLINICAL INDICATION:
FINDINGS:
IMPRESSION:
RECOMMENDATION:

Guidelines:
- Be precise and clinically actionable
- Add [Doc-N] citations for key claims
- Use standard radiology terminology
- Keep Impression concise (2-4 sentences max)
- Recommendations should be specific and evidence-based"""

LAY_SYSTEM = """You are a patient educator. Rewrite medical radiology reports in clear, compassionate language for patients with no medical background.
Guidelines:
- Use plain language, avoid jargon
- Explain what findings mean in everyday terms
- Be reassuring but honest
- Use short paragraphs
- Structure as: What we looked at → What we found → What it might mean → Next steps"""


def refinement_node(state: AgentState) -> AgentState:
    draft = state["draft_report"]
    query = state["query"]

    # Fine pass — full structured report
    try:
        fine_resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1200,
            system=REFINE_SYSTEM,
            messages=[{
                "role": "user",
                "content": f"Clinical query: {query}\n\nDraft report to refine:\n{draft}"
            }],
        )
        fine = fine_resp.content[0].text
    except Exception as e:
        print(f"Refinement error: {e}")
        fine = draft

    # Lay summary — plain language for patients
    try:
        lay_resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=600,
            system=LAY_SYSTEM,
            messages=[{
                "role": "user",
                "content": f"Please explain this radiology report in plain language:\n\n{fine}"
            }],
        )
        lay = lay_resp.content[0].text
    except Exception as e:
        print(f"Lay summary error: {e}")
        lay = "A plain-language summary could not be generated. Please ask your doctor to explain the findings."

    state["final_report"] = fine
    state["lay_summary"] = lay
    return state