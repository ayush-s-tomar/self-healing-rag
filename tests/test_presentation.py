import sys

sys.path.insert(0, "streamlit_app")

from presentation import answer_label


def test_low_best_relevance_shows_no_evidence():
    result = {
        "final_status": "answered",
        "grounded": True,
        "retrieved_chunks": [{"relevance": 0.049}],
    }

    assert answer_label(result) == "No evidence found"


def test_relevance_at_five_percent_is_not_below_threshold():
    result = {
        "final_status": "answered",
        "grounded": True,
        "retrieved_chunks": [{"relevance": 0.05}],
    }

    assert answer_label(result) == "Grounded answer"


def test_context_absence_shows_no_evidence_even_with_relevant_chunks():
    result = {
        "final_status": "answered",
        "grounded": True,
        "answer": "The context does not contain enough information.",
        "retrieved_chunks": [{"relevance": 0.9}],
    }

    assert answer_label(result) == "No evidence found"


def test_unanswered_result_keeps_cautious_fallback_label():
    result = {
        "final_status": "fallback",
        "grounded": False,
        "retrieved_chunks": [{"relevance": 0.7}],
    }

    assert answer_label(result) == "Cautious fallback"
