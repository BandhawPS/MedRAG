from typing import TypedDict, Optional, List


class AgentState(TypedDict):
    image_path: Optional[str]
    image_b64: Optional[str]
    query: str
    retrieved_docs: List[dict]       # [{text, score}]
    draft_report: str
    factuality_score: float
    validation_passed: bool
    validation_issues: List[str]
    retry_count: int
    final_report: str
    lay_summary: str