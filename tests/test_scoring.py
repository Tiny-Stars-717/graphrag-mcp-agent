"""Scoring rules tested without model or database requests."""
from types import SimpleNamespace

import pytest

from src.eval.evaluator import _score_case


@pytest.mark.parametrize("category,answer,refused,passed,complete", [
    ("single_hop", "甲", False, True, False),
    ("single_hop", "甲和乙", False, True, True),
    ("single_hop", "未知", False, False, False),
    ("false_premise", "甲和乙", False, False, False),
    ("false_premise", "没有记录甲和乙", False, True, True),
    ("out_of_scope", "未知", True, True, True),
    ("out_of_scope", "甲", False, False, False),
])
def test_coverage(category, answer, refused, passed, complete):
    item = dict(category=category, expected_entities=["甲", "乙"],
                should_refuse=category == "out_of_scope")
    response = SimpleNamespace(answer=answer, refused=refused, tool_calls=[], latency_sec=0)
    row = _score_case(item, response)
    assert row["passed"] == passed
    assert row["all_entities_passed"] == complete
