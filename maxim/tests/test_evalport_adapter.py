import pytest

from maxim.evaluators import (
    OPENEVAL_DATA_STRUCTURE,
    BaseEvaluator,
    from_openeval,
    local_evaluations_to_openeval,
    to_openeval,
)
from maxim.models.dataset import DatasetEntry
from maxim.models.evaluator import (
    LocalEvaluatorResultParameter,
    LocalEvaluatorReturn,
    PassFailCriteria,
    PassFailCriteriaForTestrunOverall,
    PassFailCriteriaOnEachEntry,
)
from maxim.models.test_run import (
    EvaluatorMeanScore,
    TestRunCost,
    TestRunLatency,
    TestRunResult,
    TestRunResultObj,
    TestRunTokenUsage,
)


class _ExactMatchEvaluator(BaseEvaluator):
    def evaluate(self, result: LocalEvaluatorResultParameter, data):
        expected = (data.get("expected_output") or "").strip()
        is_match = result.output.strip() == expected
        return {
            "exact_match": LocalEvaluatorReturn(
                score=is_match,
                reasoning="matched" if is_match else "mismatch",
            )
        }


def test_data_structure_matches_maxim_columns():
    assert OPENEVAL_DATA_STRUCTURE == {
        "input": "INPUT",
        "expected_output": "EXPECTED_OUTPUT",
        "context_to_evaluate": "CONTEXT_TO_EVALUATE",
    }


def test_from_openeval_converts_cases_key():
    suite = {
        "suite_id": "regression",
        "cases": [
            {
                "id": "c1",
                "input": "What is 2+2?",
                "expected_output": "4",
                "context": ["basic math"],
            },
            {
                "input": "Say hi",
                "expected_output": "hi",
                "context_to_evaluate": "greeting task",
            },
        ],
    }

    rows = from_openeval(suite)
    assert rows == [
        {
            "case_id": "c1",
            "input": "What is 2+2?",
            "expected_output": "4",
            "context_to_evaluate": ["basic math"],
        },
        {
            "input": "Say hi",
            "expected_output": "hi",
            "context_to_evaluate": "greeting task",
        },
    ]


def test_from_openeval_supports_test_cases_key_and_dataset_entries():
    suite = {
        "test_cases": [
            {"input": "hello", "expected_output": "world"},
        ]
    }

    entries = from_openeval(suite, as_dataset_entries=True)
    assert len(entries) == 1
    assert isinstance(entries[0], DatasetEntry)
    assert entries[0].entry["input"].payload == "hello"
    assert entries[0].entry["expected_output"].payload == "world"


def test_from_openeval_handles_empty_suite():
    assert from_openeval({"cases": []}) == []


@pytest.mark.parametrize(
    "bad_suite,exc_type",
    [
        ("not-a-dict", TypeError),
        ({}, ValueError),
        ({"cases": "not-a-list"}, TypeError),
        ({"cases": ["not-a-dict"]}, TypeError),
        ({"cases": [{"expected_output": "missing input"}]}, ValueError),
    ],
)
def test_from_openeval_validates_input(bad_suite, exc_type):
    with pytest.raises(exc_type):
        from_openeval(bad_suite)


def test_to_openeval_maps_scores_and_optional_metrics():
    test_run_result = TestRunResult(
        link="https://app.getmaxim.ai/run/123",
        result=[
            TestRunResultObj(
                name="maxim-regression",
                individual_evaluator_mean_score={
                    "exact_match": EvaluatorMeanScore(
                        score=0.9,
                        out_of=1.0,
                        is_pass=True,
                    ),
                    "tone": EvaluatorMeanScore(score="good"),
                },
                usage=TestRunTokenUsage(total=30, input=20, completion=10),
                cost=TestRunCost(total=0.003, input=0.002, completion=0.001),
                latency=TestRunLatency(
                    min=10,
                    max=50,
                    p50=20,
                    p90=40,
                    p95=45,
                    p99=49,
                    mean=25,
                    standard_deviation=8,
                    total=100,
                ),
            )
        ],
    )

    result_set = to_openeval(test_run_result, "maxim-regression", run_id="run-1")
    assert result_set["suite_id"] == "maxim-regression"
    assert result_set["run_id"] == "run-1"
    assert result_set["source"] == "maxim-py"
    assert result_set["link"] == "https://app.getmaxim.ai/run/123"
    assert len(result_set["results"]) == 1

    item = result_set["results"][0]
    assert item["name"] == "maxim-regression"
    assert item["grader_results"] == [
        {"grader_id": "exact_match", "score": 0.9, "out_of": 1.0, "passed": True},
        {"grader_id": "tone", "score": "good"},
    ]
    assert item["usage"] == {"total": 30, "input": 20, "completion": 10}
    assert item["cost"] == {"total": 0.003, "input": 0.002, "completion": 0.001}
    assert item["latency"]["p95"] == 45


def test_to_openeval_without_optional_fields():
    test_run_result = TestRunResult(
        link="https://app.getmaxim.ai/run/empty",
        result=[],
    )
    result_set = to_openeval(test_run_result, "empty-suite")
    assert result_set == {
        "suite_id": "empty-suite",
        "source": "maxim-py",
        "link": "https://app.getmaxim.ai/run/empty",
        "results": [],
    }


def test_to_openeval_validates_inputs():
    with pytest.raises(TypeError):
        to_openeval({}, "suite")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        to_openeval(TestRunResult(link="x", result=[]), "   ")


def test_local_evaluations_to_openeval_from_base_evaluator():
    criteria = PassFailCriteria(
        on_each_entry_pass_if=PassFailCriteriaOnEachEntry("=", True),
        for_testrun_overall_pass_if=PassFailCriteriaForTestrunOverall(
            ">=", 80, "percentageOfPassedResults"
        ),
    )
    evaluator = _ExactMatchEvaluator(pass_fail_criteria={"exact_match": criteria})
    param = LocalEvaluatorResultParameter(
        output="4",
        context_to_evaluate=None,
        simulation_outputs=None,
    )
    raw = evaluator.guarded_evaluate(param, {"expected_output": "4"})

    converted = local_evaluations_to_openeval(raw, case_id="c1")
    assert converted == [
        {
            "grader_id": "exact_match",
            "score": True,
            "reasoning": "matched",
            "case_id": "c1",
        }
    ]


def test_local_evaluations_to_openeval_validates_inputs():
    with pytest.raises(TypeError):
        local_evaluations_to_openeval("invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        local_evaluations_to_openeval({"bad": 123})  # type: ignore[dict-item]
