"""Terminal-surface artifact definitions."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field, fields, replace
from typing import Generic, TypeVar

from typing_extensions import Self

from variopt.generic_runtime import FrozenGenericSlotsCompat

from ..spaces import CandidateEquality
from ..typevars import CandidateT
from .attempts import (
    EvaluationFailure,
    EvaluationSuccess,
    materialize_success_records,
    validated_success_payload,
)
from .records import (
    ObjectiveVectorPayload,
    ObjectiveVectorRecord,
    Observation,
    ObservationPayload,
    RequestAlignedEvaluationRecord,
)
from .refinement import CandidateRefinement

RunRecordT = TypeVar("RunRecordT", bound=RequestAlignedEvaluationRecord[object])
SuccessPayloadT = TypeVar("SuccessPayloadT")


def _aligned_refinements(
    count: int,
    refinements: Sequence[CandidateRefinement[CandidateT] | None] | None,
) -> tuple[CandidateRefinement[CandidateT] | None, ...]:
    if refinements is None or len(refinements) == 0:
        return (None,) * count
    if len(refinements) != count:
        msg = "refinements must be empty or align with records"
        raise ValueError(msg)
    return tuple(refinements)


def _success_refinements(
    successes: Sequence[EvaluationSuccess[CandidateT, SuccessPayloadT]],
) -> tuple[CandidateRefinement[CandidateT] | None, ...]:
    refinements = tuple(success.refinement for success in successes)
    if all(refinement is None for refinement in refinements):
        return ()
    return refinements


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """Immutable diagnostics event emitted during a run.

    Parameters
    ----------
    kind : str
        Stable event category.
    message : str
        Human-readable event detail.
    proposal_id : str | None, optional
        Optional proposal identifier associated with the event.
    value : float | None, optional
        Optional scalar payload carried with the event.
    """

    kind: str
    message: str
    proposal_id: str | None = None
    value: float | None = None

    def __post_init__(self) -> None:
        """Validate trace-event metadata.

        Raises
        ------
        ValueError
            If ``kind`` or ``message`` is empty, or if ``proposal_id`` is an
            empty string.
        """
        if self.kind == "":
            msg = "kind must not be empty"
            raise ValueError(msg)

        if self.message == "":
            msg = "message must not be empty"
            raise ValueError(msg)

        if self.proposal_id == "":
            msg = "proposal_id must not be empty"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, init=False)
class Trace:
    """Immutable append-only diagnostics trace.

    Parameters
    ----------
    events : Sequence[TraceEvent], default=()
        Ordered events recorded during a run.
    """

    events: tuple[TraceEvent, ...] = ()

    def __init__(self, events: Sequence[TraceEvent] = ()) -> None:
        """Create a trace with a canonical immutable event sequence."""
        object.__setattr__(self, "events", tuple(events))

    def append(self, event: TraceEvent) -> Self:
        """Return a new trace containing one additional event.

        Parameters
        ----------
        event : TraceEvent
            Event to append.

        Returns
        -------
        Self
            New trace with ``event`` appended to the end.
        """
        return type(self)(events=self.events + (event,))


@dataclass(frozen=True, slots=True, init=False)
class TerminalHistory(
    FrozenGenericSlotsCompat, ABC, Generic[CandidateT, SuccessPayloadT]
):
    """Ordered attempts and cost shared by terminal views.

    Parameters
    ----------
    successes : Sequence[EvaluationSuccess[CandidateT, SuccessPayloadT]]
        Successful attempts in feedback order, including repeated points.
    evaluation_count : int | None, optional
        Logical cost, at least the sum of all attempt costs. Omit to use the sum.
    trace : Trace | None, optional
        Run diagnostics, empty by default.
    failures : Sequence[EvaluationFailure[CandidateT]] | None, optional
        Recorded failures in encounter order.
    candidate_equal : CandidateEquality[CandidateT] | None, optional
        Revalidate successes under this rule before selecting any occurrence.
        Omit to use the validation already attached to each success.
    """

    successes: tuple[EvaluationSuccess[CandidateT, SuccessPayloadT], ...]
    evaluation_count: int
    trace: Trace
    failures: tuple[EvaluationFailure[CandidateT], ...]
    candidate_equal: InitVar[CandidateEquality[CandidateT] | None] = None
    _refinements_cache: tuple[CandidateRefinement[CandidateT] | None, ...] | None = (
        field(init=False, repr=False, compare=False)
    )

    @abstractmethod
    def __init__(
        self,
        *,
        successes: Sequence[EvaluationSuccess[CandidateT, SuccessPayloadT]],
        evaluation_count: int | None = None,
        trace: Trace | None = None,
        failures: Sequence[EvaluationFailure[CandidateT]] | None = None,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> None:
        success_tuple = tuple(successes)
        failure_tuple = () if failures is None else tuple(failures)
        cost = 0
        for success in success_tuple:
            if type(success) is not EvaluationSuccess:
                msg = "successes must contain EvaluationSuccess values"
                raise TypeError(msg)
            cost += success.evaluation_count
        for failure in failure_tuple:
            if type(failure) is not EvaluationFailure:
                msg = "failures must contain EvaluationFailure values"
                raise TypeError(msg)
            failure.__post_init__()
            cost += failure.evaluation_count

        if evaluation_count is None:
            evaluation_count = cost
        if type(evaluation_count) is not int:
            msg = "evaluation_count must be int"
            raise TypeError(msg)
        if evaluation_count < 0:
            msg = "evaluation_count must be non-negative"
            raise ValueError(msg)
        if evaluation_count < cost:
            msg = "evaluation_count must be at least the terminal attempt cost"
            raise ValueError(msg)

        if candidate_equal is not None:
            success_tuple = tuple(
                replace(success, candidate_equal=candidate_equal)
                for success in success_tuple
            )
        object.__setattr__(self, "__orig_class__", None)
        object.__setattr__(self, "successes", success_tuple)
        object.__setattr__(self, "failures", failure_tuple)
        object.__setattr__(self, "evaluation_count", evaluation_count)
        object.__setattr__(self, "trace", Trace() if trace is None else trace)
        object.__setattr__(self, "_refinements_cache", None)

    @property
    def refinements(self) -> tuple[CandidateRefinement[CandidateT] | None, ...]:
        """Read refinement reports in success order.

        Returns
        -------
        tuple[CandidateRefinement[CandidateT] | None, ...]
            Empty when no success carries refinement. Otherwise an entry per
            success, including None for points without a reported transformation.
        """
        cached_refinements = self._refinements_cache
        if cached_refinements is None:
            cached_refinements = _success_refinements(self.successes)
            object.__setattr__(self, "_refinements_cache", cached_refinements)
        return cached_refinements

    @classmethod
    def from_successes(
        cls,
        successes: Sequence[EvaluationSuccess[CandidateT, SuccessPayloadT]],
        evaluation_count: int | None = None,
        trace: Trace | None = None,
        failures: Sequence[EvaluationFailure[CandidateT]] | None = None,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> Self:
        """Build the terminal view from an ordered history.

        Parameters
        ----------
        successes : Sequence[EvaluationSuccess[CandidateT, SuccessPayloadT]]
            Successful attempts with their individual costs and refinements.
        evaluation_count : int | None, optional
            Total logical cost, including failures. Defaults to the attempt sum.
        trace : Trace | None, optional
            Diagnostics collected during the run.
        failures : Sequence[EvaluationFailure[CandidateT]] | None, optional
            Failed attempts in encounter order.
        candidate_equal : CandidateEquality[CandidateT] | None, optional
            Predicate for revalidating the supplied successes.

        Returns
        -------
        Self
            Terminal view with selection derived from the normalized successes.

        Raises
        ------
        TypeError
            If an attempt has the wrong type.
        ValueError
            If accounting or candidate alignment is inconsistent.
        """
        return cls(
            successes=successes,
            evaluation_count=evaluation_count,
            trace=trace,
            failures=failures,
            candidate_equal=candidate_equal,
        )


@dataclass(frozen=True, slots=True, init=False)
class RunReport(TerminalHistory[CandidateT, RunRecordT]):
    """Terminal report over successful evaluation records.

    Parameters
    ----------
    successes : Sequence[EvaluationSuccess[CandidateT, RunRecordT]]
        Ordered successful attempts. Repeated occurrences remain distinct.
    evaluation_count : int | None, optional
        Total logical cost. Defaults to the sum of success and failure costs.
    trace : Trace | None, optional
        Diagnostics from the run. Defaults to an empty trace.
    failures : Sequence[EvaluationFailure[CandidateT]] | None, optional
        Failed attempts in encounter order.
    candidate_equal : CandidateEquality[CandidateT] | None, optional
        Revalidate each success under this predicate. Omit to retain the
        validation of the supplied successes.

    Raises
    ------
    TypeError
        If an attempt has the wrong type, candidate equality is ambiguous,
        or a custom record cannot provide feedback for the issued proposal.
    ValueError
        If the total is below the attempt cost or candidate alignment fails.
    """

    records: tuple[RunRecordT, ...] = field(init=False, repr=False, compare=False)
    """Feedback records for the issued proposals, in success order."""

    def __init__(
        self,
        *,
        successes: Sequence[EvaluationSuccess[CandidateT, RunRecordT]],
        evaluation_count: int | None = None,
        trace: Trace | None = None,
        failures: Sequence[EvaluationFailure[CandidateT]] | None = None,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> None:
        """Build a report whose feedback records can all be read."""
        super(RunReport, self).__init__(
            successes=successes,
            evaluation_count=evaluation_count,
            trace=trace,
            failures=failures,
            candidate_equal=candidate_equal,
        )
        # A custom payload may have a valid evaluated request but no way to
        # project it onto the source. Reject it before returning the report.
        object.__setattr__(self, "records", materialize_success_records(self.successes))

    @classmethod
    def from_records(
        cls,
        records: Sequence[RequestAlignedEvaluationRecord[CandidateT]],
        evaluation_count: int | None = None,
        trace: Trace | None = None,
        refinements: Sequence[CandidateRefinement[CandidateT] | None] | None = None,
        failures: Sequence[EvaluationFailure[CandidateT]] | None = None,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> "RunReport[CandidateT, RequestAlignedEvaluationRecord[CandidateT]]":
        """Build a terminal report from an arbitrary record sequence.

        Parameters
        ----------
        records : Sequence[RequestAlignedEvaluationRecord[CandidateT]]
            Ordered request-aligned record history to store in the report.
        evaluation_count : int | None, optional
            Defaults to one evaluation per record plus the cost of failures.
        trace : Trace | None, optional
            Optional diagnostics trace. Defaults to an empty trace.
        refinements : Sequence[CandidateRefinement[CandidateT] | None] | None, optional
            Optional record-aligned refinement provenance. ``None`` keeps the
            compact no-metadata sentinel. Aligned all-``None`` metadata is
            canonicalized to the same sentinel.
        failures : Sequence[EvaluationFailure[CandidateT]] | None, optional
            Recorded failed evaluation attempts.
        candidate_equal : CandidateEquality[CandidateT] | None, optional
            Explicit candidate equality predicate used to validate refinement
            alignment. When absent, strict scalar Python equality is used.

        Returns
        -------
        RunReport[CandidateT, RequestAlignedEvaluationRecord[CandidateT]]
            Run report with a checked request for each evaluated candidate.

        Raises
        ------
        TypeError
            If a custom record does not address the issued proposal or
            candidate equality is ambiguous.
        ValueError
            If the records and refinements conflict or the reported cost
            does not cover all attempts.
        """
        aligned = _aligned_refinements(len(records), refinements)
        successes = tuple(
            EvaluationSuccess(
                request=record.request.at_candidate(record.candidate),
                payload=record,
                refinement=refinement,
                candidate_equal=candidate_equal,
            )
            for record, refinement in zip(records, aligned, strict=True)
        )
        return RunReport[CandidateT, RequestAlignedEvaluationRecord[CandidateT]](
            successes=successes,
            evaluation_count=evaluation_count,
            trace=trace,
            failures=failures,
        )


@dataclass(frozen=True, slots=True, init=False)
class RunResult(TerminalHistory[CandidateT, ObservationPayload]):
    """Scalar result with an optional tie choice by success occurrence.

    Parameters
    ----------
    successes : Sequence[EvaluationSuccess[CandidateT, ObservationPayload]]
        Ordered successful attempts. Repeated occurrences remain distinct.
    evaluation_count : int | None, optional
        Total logical cost. Defaults to the sum of success and failure costs.
    trace : Trace | None, optional
        Diagnostics from the run. Defaults to an empty trace.
    failures : Sequence[EvaluationFailure[CandidateT]] | None, optional
        Failed attempts in encounter order.
    candidate_equal : CandidateEquality[CandidateT] | None, optional
        Revalidate each success under this predicate. Omit to retain the
        validation of the supplied successes.
    best_index : int | None, optional
        Zero-based index into successes. It must select a minimum score.
        None selects the first minimum, or no success for an empty history.
        Automatic selection is recomputed when the history changes.

    Raises
    ------
    TypeError
        If an attempt has the wrong type or candidate equality is ambiguous.
    ValueError
        If the total is below the attempt cost or candidate alignment fails,
        or the requested index does not select a minimum score.
    """

    best_index: int | None = None
    best_success: EvaluationSuccess[CandidateT, ObservationPayload] | None = field(
        init=False, compare=False
    )
    _observations_cache: tuple[Observation[CandidateT], ...] | None = field(
        init=False, repr=False, compare=False
    )
    _best_observation_cache: Observation[CandidateT] | None = field(
        init=False, repr=False, compare=False
    )

    def __init__(
        self,
        *,
        successes: Sequence[EvaluationSuccess[CandidateT, ObservationPayload]],
        evaluation_count: int | None = None,
        trace: Trace | None = None,
        failures: Sequence[EvaluationFailure[CandidateT]] | None = None,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
        best_index: int | None = None,
    ) -> None:
        object.__setattr__(self, "best_index", best_index)
        super(RunResult, self).__init__(
            successes=successes,
            evaluation_count=evaluation_count,
            trace=trace,
            failures=failures,
            candidate_equal=candidate_equal,
        )

        best = min(
            self.successes,
            key=lambda success: validated_success_payload(success).score,
            default=None,
        )
        if self.best_index is not None:
            if type(self.best_index) is not int:
                msg = "best_index must be int"
                raise TypeError(msg)
            if not 0 <= self.best_index < len(self.successes):
                msg = "best_index must refer to an occurrence in successes"
                raise ValueError(msg)
            chosen = self.successes[self.best_index]
            if best is None or chosen.payload.score != best.payload.score:
                msg = "best_index must select a minimal success score"
                raise ValueError(msg)
            best = chosen
        object.__setattr__(self, "best_success", best)
        object.__setattr__(self, "_observations_cache", None)
        object.__setattr__(self, "_best_observation_cache", None)

    @property
    def observations(self) -> tuple[Observation[CandidateT], ...]:
        """Return scalar observations projected from request-owned successes."""
        cached_observations = self._observations_cache
        if cached_observations is None:
            cached_observations = tuple(
                success.scalar_observation() for success in self.successes
            )
            object.__setattr__(self, "_observations_cache", cached_observations)
        return cached_observations

    @property
    def best_observation(self) -> Observation[CandidateT] | None:
        """Return the best scalar observation projection, if any."""
        if self.best_success is None:
            return None
        cached_observation = self._best_observation_cache
        if cached_observation is None:
            cached_observation = self.best_success.scalar_observation()
            object.__setattr__(self, "_best_observation_cache", cached_observation)
        return cached_observation

    @classmethod
    def from_observations(
        cls,
        observations: Sequence[Observation[CandidateT]],
        evaluation_count: int | None = None,
        trace: Trace | None = None,
        refinements: Sequence[CandidateRefinement[CandidateT] | None] | None = None,
        failures: Sequence[EvaluationFailure[CandidateT]] | None = None,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> Self:
        """Build a scalar run summary from an observation history.

        Parameters
        ----------
        observations : Sequence[Observation[CandidateT]]
            Ordered scalar observation history.
        evaluation_count : int | None, optional
            Defaults to one evaluation per observation plus the cost of failures.
        trace : Trace | None, optional
            Optional diagnostics trace. Defaults to an empty trace.
        refinements : Sequence[CandidateRefinement[CandidateT] | None] | None, optional
            Optional observation-aligned refinement provenance. ``None`` keeps
            the compact no-metadata sentinel.
        failures : Sequence[EvaluationFailure[CandidateT]] | None, optional
            Recorded failed evaluation attempts.
        candidate_equal : CandidateEquality[CandidateT] | None, optional
            Explicit candidate equality predicate used to validate refinement
            alignment. When absent, strict scalar Python equality is used.

        Returns
        -------
        Self
            Terminal scalar summary ordered by successful attempt slot.
        """
        aligned = _aligned_refinements(len(observations), refinements)
        successes = tuple(
            EvaluationSuccess.from_scalar_observation(
                observation=observation,
                refinement=refinement,
                candidate_equal=candidate_equal,
            )
            for observation, refinement in zip(observations, aligned, strict=True)
        )
        return cls(
            successes=successes,
            evaluation_count=evaluation_count,
            trace=trace,
            failures=failures,
        )


def dominates_objective_scores(
    *,
    left_scores: tuple[float, ...],
    right_scores: tuple[float, ...],
) -> bool:
    """Return whether one score vector dominates another.

    Parameters
    ----------
    left_scores : tuple[float, ...]
        Candidate dominating score vector in canonical minimization form.
    right_scores : tuple[float, ...]
        Candidate dominated score vector in canonical minimization form.

    Returns
    -------
    bool
        ``True`` when ``left_scores`` is component-wise no worse than
        ``right_scores`` and strictly better in at least one component.

    Raises
    ------
    ValueError
        If the two vectors do not share the same dimension.
    """
    if len(left_scores) != len(right_scores):
        msg = "objective score vectors must have the same dimension"
        raise ValueError(msg)

    strictly_better = False
    for left_score, right_score in zip(left_scores, right_scores, strict=True):
        if left_score > right_score:
            return False
        if left_score < right_score:
            strictly_better = True

    return strictly_better


def collect_nondominated_records(
    records: tuple[ObjectiveVectorRecord[CandidateT], ...],
) -> tuple[ObjectiveVectorRecord[CandidateT], ...]:
    """Return the stable nondominated frontier of vector-valued records.

    Parameters
    ----------
    records : tuple[ObjectiveVectorRecord[CandidateT], ...]
        Candidate vector-valued records in the desired output stability order.

    Returns
    -------
    tuple[ObjectiveVectorRecord[CandidateT], ...]
        Nondominated subset of ``records`` in stable input order.
    """
    nondominated_records: list[ObjectiveVectorRecord[CandidateT]] = []
    for candidate_record in records:
        if any(
            dominates_objective_scores(
                left_scores=other_record.objective_scores,
                right_scores=candidate_record.objective_scores,
            )
            for other_record in records
            if other_record is not candidate_record
        ):
            continue
        nondominated_records.append(candidate_record)

    return tuple(nondominated_records)


def collect_nondominated_successes(
    successes: tuple[EvaluationSuccess[CandidateT, ObjectiveVectorPayload], ...],
) -> tuple[EvaluationSuccess[CandidateT, ObjectiveVectorPayload], ...]:
    """Return the stable nondominated frontier of vector-valued successes."""
    nondominated_successes: list[
        EvaluationSuccess[CandidateT, ObjectiveVectorPayload]
    ] = []
    for candidate_success in successes:
        if any(
            dominates_objective_scores(
                left_scores=other_success.payload.objective_scores,
                right_scores=candidate_success.payload.objective_scores,
            )
            for other_success in successes
            if other_success is not candidate_success
        ):
            continue
        nondominated_successes.append(candidate_success)

    return tuple(nondominated_successes)


@dataclass(frozen=True, slots=True, init=False)
class NondominatedRunSurface(TerminalHistory[CandidateT, ObjectiveVectorPayload]):
    """Stable nondominated subsequence of a vector evaluation history.

    Parameters
    ----------
    successes : Sequence[EvaluationSuccess[CandidateT, ObjectiveVectorPayload]]
        Ordered successful attempts. Repeated occurrences remain distinct.
    evaluation_count : int | None, optional
        Total logical cost. Defaults to the sum of success and failure costs.
    trace : Trace | None, optional
        Diagnostics from the run. Defaults to an empty trace.
    failures : Sequence[EvaluationFailure[CandidateT]] | None, optional
        Failed attempts in encounter order.
    candidate_equal : CandidateEquality[CandidateT] | None, optional
        Revalidate each success under this predicate. Omit to retain the
        validation of the supplied successes.

    Raises
    ------
    TypeError
        If an attempt has the wrong type or candidate equality is ambiguous.
    ValueError
        If the total is below the attempt cost or candidate alignment fails,
        or the objective vectors have different dimensions.
    """

    nondominated_successes: tuple[
        EvaluationSuccess[CandidateT, ObjectiveVectorPayload], ...
    ] = field(init=False, compare=False)
    _records_cache: tuple[ObjectiveVectorRecord[CandidateT], ...] | None = field(
        init=False, repr=False, compare=False
    )
    _nondominated_records_cache: (
        tuple[ObjectiveVectorRecord[CandidateT], ...] | None
    ) = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        *,
        successes: Sequence[EvaluationSuccess[CandidateT, ObjectiveVectorPayload]],
        evaluation_count: int | None = None,
        trace: Trace | None = None,
        failures: Sequence[EvaluationFailure[CandidateT]] | None = None,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> None:
        """Select the nondominated occurrences in the normalized history."""
        super(NondominatedRunSurface, self).__init__(
            successes=successes,
            evaluation_count=evaluation_count,
            trace=trace,
            failures=failures,
            candidate_equal=candidate_equal,
        )
        dimensions = {
            len(validated_success_payload(success).objective_scores)
            for success in self.successes
        }
        if len(dimensions) > 1:
            msg = "all objective score vectors must share one dimension"
            raise ValueError(msg)
        object.__setattr__(
            self,
            "nondominated_successes",
            collect_nondominated_successes(self.successes),
        )
        object.__setattr__(self, "_records_cache", None)
        object.__setattr__(self, "_nondominated_records_cache", None)

    @property
    def records(self) -> tuple[ObjectiveVectorRecord[CandidateT], ...]:
        """Return vector records projected from request-owned successes."""
        cached_records = self._records_cache
        if cached_records is None:
            cached_records = tuple(
                success.vector_record() for success in self.successes
            )
            object.__setattr__(self, "_records_cache", cached_records)
        return cached_records

    @property
    def nondominated_records(self) -> tuple[ObjectiveVectorRecord[CandidateT], ...]:
        """Return nondominated vector record projections."""
        cached_records = self._nondominated_records_cache
        if cached_records is None:
            cached_records = tuple(
                success.vector_record() for success in self.nondominated_successes
            )
            object.__setattr__(self, "_nondominated_records_cache", cached_records)
        return cached_records

    @classmethod
    def from_records(
        cls,
        records: Sequence[ObjectiveVectorRecord[CandidateT]],
        evaluation_count: int | None = None,
        trace: Trace | None = None,
        refinements: Sequence[CandidateRefinement[CandidateT] | None] | None = None,
        failures: Sequence[EvaluationFailure[CandidateT]] | None = None,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> Self:
        """Build a nondominated surface from vector-valued records.

        Parameters
        ----------
        records : Sequence[ObjectiveVectorRecord[CandidateT]]
            Full ordered vector-valued record history.
        evaluation_count : int | None, optional
            Defaults to one evaluation per record plus the cost of failures.
        trace : Trace | None, optional
            Optional diagnostics trace. Defaults to an empty trace.
        refinements : Sequence[CandidateRefinement[CandidateT] | None] | None, optional
            Optional record-aligned refinement provenance. ``None`` keeps the
            compact no-metadata sentinel.
        failures : Sequence[EvaluationFailure[CandidateT]] | None, optional
            Recorded failed evaluation attempts.
        candidate_equal : CandidateEquality[CandidateT] | None, optional
            Explicit candidate equality predicate used to validate refinement
            alignment. When absent, strict scalar Python equality is used.

        Returns
        -------
        Self
            Terminal surface whose frontier is the stable nondominated subset
            of ``records``.
        """
        aligned = _aligned_refinements(len(records), refinements)
        successes = tuple(
            EvaluationSuccess(
                request=record.request.at_candidate(record.candidate),
                payload=record,
                refinement=refinement,
                candidate_equal=candidate_equal,
            )
            for record, refinement in zip(records, aligned, strict=True)
        )
        return cls(
            successes=tuple(_as_vector_success(success) for success in successes),
            evaluation_count=evaluation_count,
            trace=trace,
            failures=failures,
        )

    @classmethod
    def from_report(
        cls,
        report: RunReport[CandidateT, ObjectiveVectorRecord[CandidateT]],
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> Self:
        """Materialize a nondominated surface from a run report.

        Parameters
        ----------
        report : RunReport[CandidateT, ObjectiveVectorRecord[CandidateT]]
            Run report carrying vector-valued evaluation records.
        candidate_equal : CandidateEquality[CandidateT] | None, optional
            Recheck the report's records before extracting vector values.
            Omit to keep each success's existing validation.

        Returns
        -------
        Self
            Terminal nondominated surface derived from ``report``.
        """
        return cls(
            successes=tuple(
                _as_vector_success(
                    success
                    if candidate_equal is None
                    else replace(success, candidate_equal=candidate_equal)
                )
                for success in report.successes
            ),
            evaluation_count=report.evaluation_count,
            trace=report.trace,
            failures=report.failures,
        )


def _as_vector_success(
    success: EvaluationSuccess[CandidateT, ObjectiveVectorRecord[CandidateT]],
) -> EvaluationSuccess[CandidateT, ObjectiveVectorPayload]:
    record = success.payload
    return success.with_payload(
        ObjectiveVectorPayload(
            objective_values=record.objective_values,
            objective_scores=record.objective_scores,
            elapsed_seconds=record.elapsed_seconds,
        )
    )


def _terminal_getstate(self: FrozenGenericSlotsCompat) -> list[object | None]:
    # Derived selections and projections are never a second input on restore.
    return [getattr(self, item.name) if item.init else None for item in fields(self)]


def _terminal_setstate(
    self: FrozenGenericSlotsCompat, state: list[object | None]
) -> None:
    schema = fields(self)
    if len(state) != len(schema):
        msg = (
            "terminal artifact pickle state field count mismatch: "
            f"expected {len(schema)}, got {len(state)}"
        )
        raise TypeError(msg)
    inputs = {
        item.name: value for item, value in zip(schema, state, strict=True) if item.init
    }
    if inputs["evaluation_count"] is None:
        msg = "evaluation_count must be int"
        raise TypeError(msg)
    type(self).__init__(self, **inputs)


for _surface in (RunReport, RunResult, NondominatedRunSurface):
    type.__setattr__(_surface, "__getstate__", _terminal_getstate)
    type.__setattr__(_surface, "__setstate__", _terminal_setstate)
