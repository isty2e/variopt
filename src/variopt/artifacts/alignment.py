"""Logical alignment validation for request-owned evaluation attempts."""

from dataclasses import replace

from typing_extensions import TypeVar

from ..spaces import CandidateEquality
from ..spaces.equality import candidates_match
from ..typevars import CandidateT
from .attempts import EvaluationAttemptBatch, EvaluationFailure, EvaluationSuccess
from .requests import EvaluationRequest, Proposal

PayloadT = TypeVar("PayloadT")


def proposals_match(
    issued: Proposal[CandidateT],
    returned: Proposal[CandidateT],
    *,
    candidate_equal: CandidateEquality[CandidateT] | None,
) -> bool:
    """Match a returned proposal to its issued ID and search point.

    Parameters
    ----------
    issued, returned : Proposal[CandidateT]
        Original proposal and its possibly transported counterpart.
    candidate_equal : CandidateEquality[CandidateT] | None
        Space predicate, or None for scalar equality.

    Returns
    -------
    bool
        Whether both identifiers and both candidates match.

    Raises
    ------
    TypeError
        If candidate equality does not produce a scalar bool.
    """
    return issued.proposal_id == returned.proposal_id and candidates_match(
        issued.candidate, returned.candidate, candidate_equal=candidate_equal
    )


def validate_aligned_attempts(
    requests: tuple[EvaluationRequest[CandidateT], ...],
    attempts: EvaluationAttemptBatch[CandidateT, PayloadT],
    *,
    candidate_equal: CandidateEquality[CandidateT] | None = None,
) -> EvaluationAttemptBatch[CandidateT, PayloadT]:
    """Match issued slots and bind each success to the receiving space.

    Parameters
    ----------
    requests : tuple[EvaluationRequest[CandidateT], ...]
        Canonical request slots submitted to an evaluator or kernel.
    attempts : EvaluationAttemptBatch[CandidateT, PayloadT]
        Dense attempt batch returned for those slots.
    candidate_equal : CandidateEquality[CandidateT] | None, optional
        Explicit candidate equality predicate used to validate request and
        refinement alignment.

    Returns
    -------
    EvaluationAttemptBatch[CandidateT, PayloadT]
        Validated slots with coordinator-owned equality for later projections.

    Raises
    ------
    TypeError
        If an explicit candidate equality predicate does not return ``bool``.
    ValueError
        If the attempt batch does not carry logically equivalent requests in
        the same slots.
    """
    if len(attempts.requests) != len(requests):
        msg = "attempt batch must contain exactly one slot per request"
        raise ValueError(msg)

    for expected_request, attempt_request, attempt in zip(
        requests,
        attempts.requests,
        attempts.attempts,
        strict=True,
    ):
        if type(attempt) is EvaluationFailure:
            source = attempt_request.proposal
        elif type(attempt) is EvaluationSuccess:
            source = attempt.source_proposal
        else:
            msg = "invalid evaluation attempt"
            raise TypeError(msg)

        if (
            expected_request.proposal_evaluation_spec
            == attempt_request.proposal_evaluation_spec
            and proposals_match(
                expected_request.proposal, source, candidate_equal=candidate_equal
            )
        ):
            continue

        msg = "attempt batch requests must align with input request order"
        raise ValueError(msg)

    return revalidate_successes(attempts, candidate_equal=candidate_equal)


def revalidate_successes(
    attempts: EvaluationAttemptBatch[CandidateT, PayloadT],
    *,
    candidate_equal: CandidateEquality[CandidateT] | None,
) -> EvaluationAttemptBatch[CandidateT, PayloadT]:
    """Recheck successful slots and retain their validation for feedback.

    Parameters
    ----------
    attempts : EvaluationAttemptBatch[CandidateT, PayloadT]
        Slots after transport or materialization.
    candidate_equal : CandidateEquality[CandidateT] | None
        Predicate of the receiving space, or None to keep the original binding.

    Returns
    -------
    EvaluationAttemptBatch[CandidateT, PayloadT]
        Slots in input order. Failures own no candidate comparisons.

    Raises
    ------
    TypeError
        If the predicate does not return a bool.
    ValueError
        If a refinement or record contradicts the evaluated request.
    """
    if candidate_equal is None or not attempts.successes:
        return attempts

    return EvaluationAttemptBatch(
        attempts=(
            replace(attempt, candidate_equal=candidate_equal)
            if type(attempt) is EvaluationSuccess
            else attempt
            for attempt in attempts.attempts
        )
    )
