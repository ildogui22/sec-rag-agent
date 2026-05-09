from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


def _add_or_reset(existing: list, new: list) -> list:
    if new is None:
        return []
    return existing + new


# agents state (memory)
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    retrieved_docs: Annotated[list, _add_or_reset]
    target_company: str
    verdict: dict
    retry_count: int
    is_finance: bool
    relevant_tickers: list
