from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

from ..models.dataset import DataStructure, DatasetEntry, LocalData
from ..models.evaluator import LocalEvaluatorReturn

if TYPE_CHECKING:
    from ..models.test_run import EvaluatorMeanScore, TestRunResult, TestRunResultObj

OPENEVAL_DATA_STRUCTURE: DataStructure = {
    "input": "INPUT",
    "expected_output": "EXPECTED_OUTPUT",
    "context_to_evaluate": "CONTEXT_TO_EVALUATE",
}


def _extract_cases(suite: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """Extract test cases from an EvalPort suite dictionary."""
    if not isinstance(suite, Mapping):
        raise TypeError("suite must be a mapping")
    raw_cases = suite.get("cases")
    if raw_cases is None:
        raw_cases = suite.get("test_cases")
    if raw_cases is None:
        raise ValueError("suite must contain a 'cases' or 'test_cases' list")
    if not isinstance(raw_cases, list):
        raise TypeError("suite cases must be a list")
    return raw_cases


def from_openeval(
    suite: Mapping[str, Any],
    *,
    as_dataset_entries: bool = False,
) -> List[Any]:
    """Convert an EvalPort suite dict into Maxim dataset rows or DatasetEntry objects.

    Each row uses keys compatible with ``OPENEVAL_DATA_STRUCTURE``:
    ``input``, ``expected_output``, and optionally ``context_to_evaluate``.
    If a case has ``id``, it is preserved on dict rows as ``case_id``.
    """
    cases = _extract_cases(suite)
    rows: List[Any] = []

    for index, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise TypeError(f"case at index {index} must be a mapping")
        if "input" not in case:
            raise ValueError(f"case at index {index} is missing required field 'input'")

        row: LocalData = {"input": case["input"]}

        if "expected_output" in case and case["expected_output"] is not None:
            row["expected_output"] = case["expected_output"]

        context = case.get("context_to_evaluate")
        if context is None:
            context = case.get("context")
        if context is not None:
            row["context_to_evaluate"] = context

        if "id" in case and case["id"] is not None:
            row["case_id"] = str(case["id"])

        if as_dataset_entries:
            rows.append(DatasetEntry.from_dict(row))
        else:
            rows.append(row)

    return rows


def _mean_score_to_grader_result(
    grader_id: str,
    mean_score: "EvaluatorMeanScore",
) -> Dict[str, Any]:
    """Convert a single EvaluatorMeanScore into an EvalPort grader result dict."""
    entry: Dict[str, Any] = {
        "grader_id": grader_id,
        "score": mean_score.score,
    }
    if mean_score.out_of is not None:
        entry["out_of"] = mean_score.out_of
    if mean_score.is_pass is not None:
        entry["passed"] = mean_score.is_pass
    return entry


def _result_obj_to_case(result_obj: "TestRunResultObj") -> Dict[str, Any]:
    """Convert a TestRunResultObj into an EvalPort result entry dict."""
    grader_results = [
        _mean_score_to_grader_result(name, mean_score)
        for name, mean_score in result_obj.individual_evaluator_mean_score.items()
    ]
    item: Dict[str, Any] = {
        "name": result_obj.name,
        "grader_results": grader_results,
    }
    if result_obj.usage is not None:
        item["usage"] = result_obj.usage.__json__()
    if result_obj.cost is not None:
        item["cost"] = result_obj.cost.__json__()
    if result_obj.latency is not None:
        item["latency"] = result_obj.latency.__json__()
    return item


def to_openeval(
    test_run_result: "TestRunResult",
    suite_id: str,
    *,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert a Maxim TestRunResult into an EvalPort-compatible ResultSet dict."""
    from ..models.test_run import TestRunResult

    if not isinstance(test_run_result, TestRunResult):
        raise TypeError("test_run_result must be a TestRunResult instance")
    if not isinstance(suite_id, str) or not suite_id.strip():
        raise ValueError("suite_id must be a non-empty string")

    payload: Dict[str, Any] = {
        "suite_id": suite_id,
        "source": "maxim-py",
        "link": test_run_result.link,
        "results": [_result_obj_to_case(obj) for obj in test_run_result.result],
    }
    if run_id is not None:
        payload["run_id"] = run_id
    return payload


def local_evaluations_to_openeval(
    evaluations: Mapping[str, LocalEvaluatorReturn],
    *,
    case_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Convert BaseEvaluator.evaluate() outputs into EvalPort grader result dicts."""
    if not isinstance(evaluations, Mapping):
        raise TypeError("evaluations must be a mapping")

    converted: List[Dict[str, Any]] = []
    for name, value in evaluations.items():
        if not isinstance(value, LocalEvaluatorReturn):
            raise TypeError(
                f"evaluation '{name}' must be a LocalEvaluatorReturn instance"
            )
        item: Dict[str, Any] = {
            "grader_id": name,
            "score": value.score,
        }
        if value.reasoning is not None:
            item["reasoning"] = value.reasoning
        if case_id is not None:
            item["case_id"] = case_id
        converted.append(item)
    return converted
