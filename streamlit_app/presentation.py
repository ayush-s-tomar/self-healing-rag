import re
from collections.abc import Mapping
from typing import Any

_CONTEXT_LACKS_INFORMATION = re.compile(
    r"\bcontext\s+(?:does not|doesn't)\s+contain\b", re.IGNORECASE
)


def answer_label(result: Mapping[str, Any]) -> str:
    sources = result.get("retrieved_chunks", [])
    best_relevance = max(
        (chunk.get("relevance", 0.0) for chunk in sources),
        default=0.0,
    )
    answer = str(result.get("answer", ""))
    if best_relevance < 0.05 or _CONTEXT_LACKS_INFORMATION.search(answer):
        return "No evidence found"
    if result.get("final_status") == "answered" and result.get("grounded", False):
        return "Grounded answer"
    return "Cautious fallback"
