"""Record shape recognition never substitutes for request ownership validation."""

import pickle
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TypeAlias

import pytest

from tests.study_support import SpaceOwnedEqualityCandidate, SpaceOwnedEqualitySpace
from variopt import (
    CandidateRefinement,
    EvaluationRequest,
    NondominatedRunSurface,
    Observation,
    Proposal,
    RunReport,
    RunResult,
)
from variopt.artifacts import (
    EvaluationSuccess,
    ObjectiveVectorPayload,
    ObjectiveVectorRecord,
    ObservationPayload,
    ProposalEvaluationSpec,
    materialize_success_record,
)
from variopt.artifacts.records import is_request_aligned_record

BuiltinRecord: TypeAlias = Observation[int] | ObjectiveVectorRecord[int]


@dataclass(slots=True)
class StructuralRecord:
    request: EvaluationRequest[int]
    candidate: int


@dataclass(slots=True)
class ReconstructedRecord:
    """A custom serializer that rebuilds the request and may change one field."""

    request: EvaluationRequest[float]
    candidate: float
    change: str

    def __reduce__(
        self,
    ) -> tuple[
        type["ReconstructedRecord"], tuple[EvaluationRequest[float], float, str]
    ]:
        proposal = self.request.proposal
        if self.change == "id":
            proposal = replace(proposal, proposal_id="other")
        if self.change == "source":
            proposal = replace(proposal, candidate=2.0)
        candidate = -self.candidate if self.change == "sign" else self.candidate
        return type(self), (
            EvaluationRequest(proposal=proposal),
            candidate,
            self.change,
        )


class RecordView:
    """Expose a custom record through an otherwise frozen payload."""

    __slots__ = ()
    record: StructuralRecord

    @property
    def request(self) -> EvaluationRequest[int]:
        return self.record.request

    @property
    def candidate(self) -> int:
        return self.record.candidate


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestOwningScalarPayload(ObservationPayload, RecordView):
    record: StructuralRecord


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestOwningVectorPayload(ObjectiveVectorPayload, RecordView):
    record: StructuralRecord


class RecordSubclass(Observation[int]):
    pass


class IncompleteRecord:
    candidate: int = 1


class WrongRequestRecord:
    candidate: int = 1
    request: str = "not a request"


def scalar_record() -> Observation[int]:
    return Observation(
        proposal=Proposal(candidate=2), candidate=2, value=4.0, score=4.0
    )


def vector_record() -> ObjectiveVectorRecord[int]:
    return ObjectiveVectorRecord(
        proposal=Proposal(candidate=2),
        candidate=2,
        objective_values=(4.0, 2.0),
        objective_scores=(4.0, 2.0),
    )


@pytest.mark.parametrize("record_factory", [scalar_record, vector_record])
def test_builtin_record_shape_retains_actual_request_type_check(
    record_factory: Callable[[], BuiltinRecord],
) -> None:
    record = record_factory()
    assert is_request_aligned_record(record)

    object.__setattr__(record, "request", "not a request")
    assert not is_request_aligned_record(record)


@pytest.mark.parametrize("record_factory", [scalar_record, vector_record])
@pytest.mark.parametrize("missing_field", ["candidate", "request"])
def test_incomplete_builtin_record_is_not_classified_by_type_alone(
    record_factory: Callable[[], BuiltinRecord], missing_field: str
) -> None:
    record = record_factory()
    object.__delattr__(record, missing_field)

    assert not is_request_aligned_record(record)


@pytest.mark.parametrize(
    "payload",
    [
        ObservationPayload(value=4.0, score=4.0),
        ObjectiveVectorPayload(objective_values=(4.0,), objective_scores=(4.0,)),
        None,
        {"request": EvaluationRequest(proposal=Proposal(candidate=1)), "candidate": 1},
        IncompleteRecord(),
        WrongRequestRecord(),
    ],
)
def test_request_free_and_incomplete_payloads_are_not_records(payload: object) -> None:
    assert not is_request_aligned_record(payload)


@pytest.mark.parametrize(
    "factory",
    [
        StructuralRecord,
        lambda request, candidate: RequestOwningScalarPayload(
            record=StructuralRecord(request, candidate), value=4.0, score=4.0
        ),
        lambda request, candidate: RequestOwningVectorPayload(
            record=StructuralRecord(request, candidate),
            objective_values=(4.0,),
            objective_scores=(4.0,),
        ),
    ],
)
def test_structural_payload_and_request_free_subclass_keep_ownership_validation(
    factory: Callable[
        [EvaluationRequest[int], int],
        StructuralRecord | RequestOwningScalarPayload | RequestOwningVectorPayload,
    ],
) -> None:
    request = EvaluationRequest(proposal=Proposal(candidate=2))
    payload = factory(request, 2)
    assert is_request_aligned_record(payload)
    success = EvaluationSuccess(request=request, payload=payload)
    assert success.payload is payload

    with pytest.raises(ValueError, match="payload candidate must match"):
        EvaluationSuccess(request=request, payload=factory(request, 3))


def test_projection_and_selection_recheck_the_record_before_reading_scores() -> None:
    request = EvaluationRequest(proposal=Proposal(candidate=2))
    record = StructuralRecord(request, 2)
    scalar = EvaluationSuccess(
        request=request,
        payload=RequestOwningScalarPayload(record=record, value=4.0, score=4.0),
    )
    vector = EvaluationSuccess(
        request=request,
        payload=RequestOwningVectorPayload(
            record=record, objective_values=(4.0,), objective_scores=(4.0,)
        ),
    )
    assert RunResult(successes=(scalar,)).best_success is scalar
    assert NondominatedRunSurface(successes=(vector,)).nondominated_successes == (
        vector,
    )

    record.candidate = 3

    with pytest.raises(ValueError, match="payload candidate"):
        scalar.scalar_observation()
    with pytest.raises(ValueError, match="payload candidate"):
        vector.vector_record()
    with pytest.raises(ValueError, match="payload candidate"):
        RunResult(successes=(scalar,))
    with pytest.raises(ValueError, match="payload candidate"):
        NondominatedRunSurface(successes=(vector,))


def test_record_subclass_keeps_structural_fallback_and_alignment() -> None:
    record = RecordSubclass(
        proposal=Proposal(candidate=2), candidate=2, value=4.0, score=4.0
    )
    assert is_request_aligned_record(record)
    assert EvaluationSuccess(request=record.request, payload=record).payload is record

    with pytest.raises(ValueError, match="payload candidate must match"):
        EvaluationSuccess(
            request=EvaluationRequest(proposal=Proposal(candidate=3)), payload=record
        )


@pytest.mark.parametrize("record_factory", [scalar_record, vector_record])
def test_builtin_record_shape_does_not_certify_candidate_alignment(
    record_factory: Callable[[], BuiltinRecord],
) -> None:
    record = record_factory()
    wrong_request = EvaluationRequest(proposal=Proposal(candidate=3))

    assert is_request_aligned_record(record)
    with pytest.raises(ValueError, match="payload candidate must match"):
        EvaluationSuccess(request=wrong_request, payload=record)


@pytest.mark.parametrize("record_factory", [scalar_record, vector_record])
def test_record_payload_replacement_revalidates_candidate_alignment(
    record_factory: Callable[[], BuiltinRecord],
) -> None:
    record = record_factory()
    success = EvaluationSuccess(request=record.request, payload=record)
    mismatched = replace(record, candidate=3)

    with pytest.raises(ValueError, match="payload candidate must match"):
        success.with_payload(mismatched)


def test_builtin_refined_record_uses_space_owned_equality() -> None:
    space = SpaceOwnedEqualitySpace()
    source = SpaceOwnedEqualityCandidate(2)
    refined = SpaceOwnedEqualityCandidate(1)
    source_request = EvaluationRequest(proposal=Proposal(candidate=source))
    refined_request = EvaluationRequest(proposal=Proposal(candidate=refined))
    record = Observation(
        request=source_request,
        candidate=SpaceOwnedEqualityCandidate(1),
        value=1.0,
        score=1.0,
    )
    refinement = CandidateRefinement(
        source_candidate=source,
        refined_candidate=SpaceOwnedEqualityCandidate(1),
        changed_leaf_paths=(),
    )

    success = EvaluationSuccess(
        request=refined_request,
        payload=record,
        refinement=refinement,
        candidate_equal=space.candidates_equal,
    )

    assert success.payload is record
    with pytest.raises(ValueError, match="payload candidate must match"):
        success.with_payload(replace(record, candidate=SpaceOwnedEqualityCandidate(0)))


@pytest.mark.parametrize("field", ["candidate", "source", "proposal_id", "spec"])
def test_reusing_a_custom_record_does_not_certify_its_changed_fields(
    field: str,
) -> None:
    source = EvaluationRequest(proposal=Proposal(candidate=10, proposal_id="issued"))
    record = StructuralRecord(request=source, candidate=5)
    success = EvaluationSuccess(
        request=source.at_candidate(5),
        payload=record,
        refinement=CandidateRefinement(
            source_candidate=10, refined_candidate=5, changed_leaf_paths=()
        ),
    )
    assert materialize_success_record(success) is record

    if field == "candidate":
        record.candidate = 6
    elif field == "source":
        record.request = source.at_candidate(9)
    elif field == "proposal_id":
        record.request = EvaluationRequest(
            proposal=Proposal(candidate=10, proposal_id="other")
        )
    else:
        record.request = replace(
            source, proposal_evaluation_spec=ProposalEvaluationSpec()
        )

    assert not success.can_materialize_record_payload(record)
    with pytest.raises(TypeError, match="cannot be materialized"):
        success.as_record_success()
    with pytest.raises(TypeError, match="cannot be materialized"):
        RunReport(successes=(success,))
    with pytest.raises(ValueError, match="payload"):
        replace(success, evaluation_count=2)
    with pytest.raises(ValueError, match="payload"):
        pickle.dumps(success)


@pytest.mark.parametrize("change", ["id", "source", "sign", "none"])
def test_record_transport_preserves_the_checked_fields_not_just_the_record(
    change: str,
) -> None:
    request = EvaluationRequest(proposal=Proposal(candidate=0.0, proposal_id="issued"))
    success = EvaluationSuccess(
        request=request,
        payload=ReconstructedRecord(request, 0.0, change),
        candidate_equal=lambda left_candidate, right_candidate: (
            left_candidate.hex() == right_candidate.hex()
        ),
    )
    encoded = pickle.dumps(success)
    if change == "none":
        restored: EvaluationSuccess[float, ReconstructedRecord] = pickle.loads(encoded)
        assert materialize_success_record(restored) is restored.payload
    else:
        with pytest.raises(TypeError, match="candidate_equal is required"):
            pickle.loads(encoded)


@pytest.mark.parametrize("field", ["candidate", "request"])
def test_transported_record_needs_new_evidence_after_rebinding(field: str) -> None:
    issued = EvaluationRequest(proposal=Proposal(candidate=1000))
    original = EvaluationSuccess(
        request=issued,
        payload=StructuralRecord(request=issued, candidate=1000),
        candidate_equal=lambda left_candidate, right_candidate: (
            left_candidate == right_candidate
        ),
    )
    success: EvaluationSuccess[int, StructuralRecord] = pickle.loads(
        pickle.dumps(original)
    )
    record = success.payload
    assert materialize_success_record(success) is record
    assert replace(success, evaluation_count=2).payload is record

    if field == "candidate":
        record.candidate = 2000
    else:
        record.request = issued.at_candidate(2000)

    assert not success.can_materialize_record_payload(record)
    with pytest.raises(TypeError, match="candidate_equal is required"):
        replace(success, evaluation_count=2)
    with pytest.raises(TypeError, match="candidate_equal is required"):
        pickle.dumps(success)

    rebound = replace(
        success,
        candidate_equal=lambda left_candidate, right_candidate: (
            left_candidate % 1000 == right_candidate % 1000
        ),
    )
    assert RunReport(successes=(rebound,)).records[0] is record


def test_custom_record_can_change_endpoint_but_only_the_source_is_feedback() -> None:
    source = EvaluationRequest(proposal=Proposal(candidate=10, proposal_id="issued"))
    evaluated = source.at_candidate(5)
    record = StructuralRecord(request=evaluated, candidate=5)
    success = EvaluationSuccess(
        request=evaluated,
        payload=record,
        refinement=CandidateRefinement(
            source_candidate=10, refined_candidate=5, changed_leaf_paths=()
        ),
    )
    assert not success.can_materialize_record_payload(record)
    record.request = source
    assert success.as_record_success().payload is record
    assert RunReport(successes=(success,)).records[0] is record
    record.request = evaluated
    with pytest.raises(TypeError, match="cannot be materialized"):
        RunReport(successes=(success,))
