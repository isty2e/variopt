"""Reduce a selected evaluation to one local-search result."""

from collections.abc import Sequence
from typing import TypeVar

from ...artifacts import (
    CandidateRefinement,
    EvaluationAttemptBatch,
    EvaluationRequest,
    EvaluationSuccess,
    KernelDiagnostics,
    ObservationPayload,
)
from ...spaces import LeafPath, StructuredSearchSpace
from ...spaces.equality import candidates_match
from ...spaces.types import SpaceCandidateValue
from .diagnostics import diagnostics_with_failed_attempts

BoundaryT = TypeVar("BoundaryT")
CandidateT = TypeVar("CandidateT", bound=SpaceCandidateValue)


def finish_local_search(
    *,
    request: EvaluationRequest[CandidateT],
    selected: EvaluationSuccess[CandidateT, ObservationPayload],
    space: StructuredSearchSpace[BoundaryT, CandidateT],
    leaf_paths: Sequence[LeafPath],
    evaluation_count: int,
    diagnostics: KernelDiagnostics,
    failed_attempts: Sequence[EvaluationAttemptBatch[CandidateT, ObservationPayload]],
) -> EvaluationAttemptBatch[CandidateT, ObservationPayload]:
    """Bind a selected probe to the outer request and the whole episode cost.

    Parameters
    ----------
    request : EvaluationRequest[CandidateT]
        Original request before local search.
    selected : EvaluationSuccess[CandidateT, ObservationPayload]
        Successful probe whose point, score, value and timing are returned.
    space : StructuredSearchSpace[BoundaryT, CandidateT]
        Space that owns candidate equality and leaf access.
    leaf_paths : Sequence[LeafPath]
        Static topology in the kernel's canonical order.
    evaluation_count : int
        Logical cost of all probes, including failures.
    diagnostics : KernelDiagnostics
        Termination status reported by the local search.
    failed_attempts : Sequence[EvaluationAttemptBatch[CandidateT, ObservationPayload]]
        Inner failures to summarize on the outer success.

    Returns
    -------
    EvaluationAttemptBatch[CandidateT, ObservationPayload]
        One slot with provenance relative to the outer request.
    """
    source = request.candidate
    target = selected.candidate
    refinement = selected.refinement
    # A probe's path report describes only its own source. A search step can
    # undo part of that displacement, so composing path sets is not valid.
    if not candidates_match(
        source,
        selected.source_proposal.candidate,
        candidate_equal=space.candidates_equal,
    ):
        space.validate(source)
        space.validate(target)
        paths = tuple(
            path
            for path in leaf_paths
            if space.leaf_value_at_validated_path(source, path)
            != space.leaf_value_at_validated_path(target, path)
        )
        refinement = (
            None
            if candidates_match(source, target, candidate_equal=space.candidates_equal)
            else CandidateRefinement(
                source_candidate=source,
                refined_candidate=target,
                changed_leaf_paths=paths,
            )
        )

    success = EvaluationSuccess(
        request=request.at_candidate(target),
        payload=selected.payload,
        evaluation_count=evaluation_count,
        refinement=refinement,
        kernel_diagnostics=diagnostics_with_failed_attempts(
            diagnostics, failed_attempts
        ),
        candidate_equal=space.candidates_equal,
    )
    return EvaluationAttemptBatch(attempts=(success,))
