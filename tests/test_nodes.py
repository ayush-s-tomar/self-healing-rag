import sys

sys.path.insert(0, "streamlit_app")

from nodes import critique_node, route_after_critique


def test_router_accepts_grounded_answers():
    assert (
        route_after_critique({"grounded": True, "retry_count": 0, "max_retries": 2})
        == "accept"
    )


def test_router_falls_back_after_retry_budget():
    assert (
        route_after_critique({"grounded": False, "retry_count": 2, "max_retries": 2})
        == "fallback"
    )


def test_router_retries_when_budget_remains():
    assert (
        route_after_critique({"grounded": False, "retry_count": 0, "max_retries": 2})
        == "retry"
    )


def test_malformed_critic_output_fails_safe(monkeypatch):
    class FakeResponse:
        content = "not json"

    class FakeClient:
        def invoke(self, prompt):
            return FakeResponse()

    monkeypatch.setattr("nodes._critic_llm", FakeClient())
    result = critique_node(
        {"retrieved_chunks": [{"text": "source text"}], "answer": "answer", "trace": []}
    )
    assert result["grounded"] is False
    assert "not valid JSON" in result["critic_reason"]
