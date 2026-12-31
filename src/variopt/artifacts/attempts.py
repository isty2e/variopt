"""Evaluation-attempt artifact definitions."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import InitVar, dataclass, field
from struct import pack
from typing import Generic, Protocol, TypeAlias, TypeGuard, overload

from typing_extensions import Self, TypeVar

from variopt.generic_runtime import FrozenGenericSlotsCompat

from ..spaces.equality import CandidateEquality, candidates_match
from ..typevars import CandidateT
from .diagnostics import KernelDiagnostics
from .records import (
    EvaluationRecord,
    ObjectiveVectorPayload,
    ObjectiveVectorRecord,
    Observation,
    ObservationPayload,
    RequestAlignedEvaluationRecord,
    is_request_aligned_record,
)
from .refinement import CandidateRefinement, require_matching_refined_candidate
from .requests import EvaluationRequest, Proposal

PayloadT_co = TypeVar("PayloadT_co", default=ObservationPayload, covariant=True)
RecordPayloadT = TypeVar(
    "RecordPayloadT",
    bound=RequestAlignedEvaluationRecord[object],
)
ProjectedPayloadT = TypeVar("ProjectedPayloadT")
MaterializerPayloadT_contra = TypeVar(
    "MaterializerPayloadT_contra",
    contravariant=True,
)
MaterializerRecordT_co = TypeVar(
    "MaterializerRecordT_co",
    bound=RequestAlignedEvaluationRecord[object],
    covariant=True,
)
ScalarObservationCandidateT = TypeVar("ScalarObservationCandidateT")
MaterializableEvaluationPayload: TypeAlias = (
    ObservationPayload
    | ObjectiveVectorPayload
    | RequestAlignedEvaluationRecord[CandidateT]
)


def _same_candidate_binding(previous: CandidateT, current: CandidateT) -> bool:
    """Check representation identity, not equivalence in a search space."""
    if previous is current:
        return True
    # Pickle writes exact ints and floats by value, without preserving aliases.
    # A space can distinguish signed zeros, or an int from an equal float.
    if type(previous) is int and type(current) is int:
        return previous == current
    if type(previous) is float and type(current) is float:
        return pack(">d", previous) == pack(">d", current)
    return False


def _same_request_metadata(
    expected: EvaluationRequest[CandidateT], actual: EvaluationRequest[CandidateT]
) -> bool:
    return (
        type(actual) is EvaluationRequest
        and actual.proposal_id == expected.proposal_id
        and actual.proposal_evaluation_spec == expected.proposal_evaluation_spec
    )


def _record_binding(
    record: RequestAlignedEvaluationRecord[CandidateT],
) -> EvaluationRecord[CandidateT]:
    """Capture the fields to check, without copying either candidate."""
    if type(record) is Observation or type(record) is ObjectiveVectorRecord:
        return record
    return EvaluationRecord(request=record.request, candidate=record.candidate)


@dataclass(frozen=True, slots=True)
class ValidatedSuccessAlignment(Generic[CandidateT]):
    """Evidence for a specific request, refinement and record after validation.

    Attributes
    ----------
    request : EvaluationRequest[CandidateT]
        Evaluated request. This owner survives transport even when two scalar
        candidates cease to share object identity.
    refinement : CandidateRefinement[CandidateT] | None
        Checked relation between the issued and evaluated candidates.
    record : RequestAlignedEvaluationRecord[CandidateT] | None
        Payload that supplied the record, if any.
    binding : EvaluationRecord[CandidateT] | None
        Request and evaluated candidate that were actually validated. Only
        built-in immutable records can serve as their own binding.
    projects_source : bool
        Whether the record can be returned directly as feedback for the source.
    """

    request: EvaluationRequest[CandidateT]
    refinement: CandidateRefinement[CandidateT] | None
    record: RequestAlignedEvaluationRecord[CandidateT] | None
    binding: EvaluationRecord[CandidateT] | None
    projects_source: bool

    def _covers_record(
        self,
        record: RequestAlignedEvaluationRecord[CandidateT] | None,
        *,
        predicate_stripped: bool,
    ) -> bool:
        """Reuse custom evidence only when transport stripped the predicate."""
        if self.record is not record:
            return False
        binding = self.binding
        if binding is record:
            return True
        if not predicate_stripped or record is None or binding is None:
            return False
        request = record.request
        return (
            _same_request_metadata(binding.request, request)
            and _same_candidate_binding(binding.request.candidate, request.candidate)
            and _same_candidate_binding(binding.candidate, record.candidate)
        )


EvaluationSuccessPickleState: TypeAlias = tuple[
    EvaluationRequest[CandidateT],
    PayloadT_co,
    int,
    CandidateRefinement[CandidateT] | None,
    KernelDiagnostics | None,
    bool,
    ValidatedSuccessAlignment[CandidateT] | None,
]


@dataclass(frozen=True, slots=True)
class EvaluationExceptionSnapshot(FrozenGenericSlotsCompat):
    """Serializable summary of an exception raised during candidate evaluation.

    Parameters
    ----------
    exception_module : str
        Module that defines the exception type.
    exception_qualname : str
        Qualified name of the exception type inside ``exception_module``.
    message : str, default=""
        Stringified exception message.
    """

    exception_module: str
    exception_qualname: str
    message: str = ""

    @classmethod
    def from_exception(cls, exception: BaseException) -> Self:
        """Build a snapshot from a recordable user-code exception.

        Parameters
        ----------
        exception : BaseException
            Exception raised while evaluating a concrete candidate. The raw
            exception object is not stored. ``KeyboardInterrupt`` and
            ``SystemExit`` are rejected because they are not recordable
            evaluation failures.

        Returns
        -------
        Self
            JSON- and pickle-friendly exception summary.

        Raises
        ------
        TypeError
            If ``exception`` is not an ``Exception`` instance.
        """
        if not isinstance(exception, Exception):
            msg = "exception must be an Exception instance"
            raise TypeError(msg)

        exception_type = type(exception)
        return cls(
            exception_module=exception_type.__module__,
            exception_qualname=exception_type.__qualname__,
            message=str(exception),
        )

    def __post_init__(self) -> None:
        """Validate snapshot fields."""
        if type(self.exception_module) is not str:
            msg = "exception_module must be str"
            raise TypeError(msg)

        if self.exception_module == "":
            msg = "exception_module must not be empty"
            raise ValueError(msg)

        if type(self.exception_qualname) is not str:
            msg = "exception_qualname must be str"
            raise TypeError(msg)

        if self.exception_qualname == "":
            msg = "exception_qualname must not be empty"
            raise ValueError(msg)

        if type(self.message) is not str:
            msg = "message must be str"
            raise TypeError(msg)

    def _pickle_state(self) -> tuple[str, str, str]:
        """Return validation-preserving pickle state."""
        return (
            self.exception_module,
            self.exception_qualname,
            self.message,
        )

    def _restore_pickle_state(self, state: tuple[str, str, str]) -> None:
        """Restore pickle state and revalidate snapshot fields."""
        exception_module, exception_qualname, message = state
        object.__setattr__(self, "__orig_class__", None)
        object.__setattr__(self, "exception_module", exception_module)
        object.__setattr__(self, "exception_qualname", exception_qualname)
        object.__setattr__(self, "message", message)
        self.__post_init__()

    @property
    def exception_type(self) -> str:
        """Return the fully qualified exception type name.

        Returns
        -------
        str
            ``"<module>.<qualname>"`` for the captured exception type.
        """
        return f"{self.exception_module}.{self.exception_qualname}"


@dataclass(frozen=True, slots=True)
class EvaluationFailure(FrozenGenericSlotsCompat, Generic[CandidateT]):
    """Recorded failure for one concrete evaluation request.

    Parameters
    ----------
    request : EvaluationRequest[CandidateT]
        Canonical request whose candidate evaluation failed.
    exception : EvaluationExceptionSnapshot
        Serializable exception summary. Raw exception objects are intentionally
        excluded from this artifact.
    evaluation_count : int, default=1
        Logical evaluation cost consumed by the failed attempt.
    """

    request: EvaluationRequest[CandidateT]
    exception: EvaluationExceptionSnapshot
    evaluation_count: int = 1

    @classmethod
    def from_exception(
        cls,
        *,
        request: EvaluationRequest[CandidateT],
        exception: Exception,
        evaluation_count: int = 1,
    ) -> Self:
        """Build a failure artifact from a recordable user-code exception.

        Parameters
        ----------
        request : EvaluationRequest[CandidateT]
            Request being evaluated when ``exception`` was raised.
        exception : Exception
            Exception raised by user evaluation code.
        evaluation_count : int, default=1
            Logical evaluation cost consumed by the failed attempt.

        Returns
        -------
        Self
            Request-aligned failure artifact.
        """
        return cls(
            request=request,
            exception=EvaluationExceptionSnapshot.from_exception(exception),
            evaluation_count=evaluation_count,
        )

    def __post_init__(self) -> None:
        """Validate failure artifact invariants."""
        if type(self.request) is not EvaluationRequest:
            msg = "request must be an EvaluationRequest"
            raise TypeError(msg)

        if type(self.exception) is not EvaluationExceptionSnapshot:
            msg = "exception must be an EvaluationExceptionSnapshot"
            raise TypeError(msg)
        self.exception.__post_init__()

        if type(self.evaluation_count) is not int:
            msg = "evaluation_count must be int"
            raise TypeError(msg)

        if self.evaluation_count < 0:
            msg = "evaluation_count must be non-negative"
            raise ValueError(msg)

    def _pickle_state(
        self,
    ) -> tuple[EvaluationRequest[CandidateT], EvaluationExceptionSnapshot, int]:
        """Return validation-preserving pickle state."""
        return (
            self.request,
            self.exception,
            self.evaluation_count,
        )

    def _restore_pickle_state(
        self,
        state: tuple[EvaluationRequest[CandidateT], EvaluationExceptionSnapshot, int],
    ) -> None:
        """Restore pickle state and revalidate failure fields."""
        request, exception, evaluation_count = state
        object.__setattr__(self, "__orig_class__", None)
        object.__setattr__(self, "request", request)
        object.__setattr__(self, "exception", exception)
        object.__setattr__(self, "evaluation_count", evaluation_count)
        self.__post_init__()

    @property
    def candidate(self) -> CandidateT:
        """Return the candidate carried by the failed request.

        Returns
        -------
        CandidateT
            Candidate that failed during evaluation.
        """
        return self.request.candidate

    @property
    def proposal(self) -> Proposal[CandidateT]:
        """Return the proposal compatibility view.

        Returns
        -------
        Proposal[CandidateT]
            Proposal owned by :attr:`request`.
        """
        return self.request.proposal

    @property
    def proposal_id(self) -> str | None:
        """Return the optional proposal identifier for the failed request.

        Returns
        -------
        str | None
            Proposal identifier carried by the failed request, if present.
        """
        return self.request.proposal_id


type.__setattr__(
    EvaluationExceptionSnapshot,
    "__getstate__",
    EvaluationExceptionSnapshot.__dict__["_pickle_state"],
)
type.__setattr__(
    EvaluationExceptionSnapshot,
    "__setstate__",
    EvaluationExceptionSnapshot.__dict__["_restore_pickle_state"],
)
type.__setattr__(
    EvaluationFailure,
    "__getstate__",
    EvaluationFailure.__dict__["_pickle_state"],
)
type.__setattr__(
    EvaluationFailure,
    "__setstate__",
    EvaluationFailure.__dict__["_restore_pickle_state"],
)


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationSuccess(FrozenGenericSlotsCompat, Generic[CandidateT, PayloadT_co]):
    """Successful evaluation attempt for one concrete request.

    Parameters
    ----------
    request : EvaluationRequest[CandidateT]
        Canonical request whose candidate produced ``payload``.
    payload : PayloadT
        Evaluation payload or a record of the same evaluated point.
    evaluation_count : int, default=1
        Logical evaluation cost consumed by the successful attempt.
    refinement : CandidateRefinement[CandidateT] | None, optional
        Optional execution-side provenance for candidate refinement before
        evaluation. The refined candidate must match ``request.candidate``.
    kernel_diagnostics : KernelDiagnostics | None, optional
        Optional diagnostics emitted by the kernel episode that produced this
        success.
    candidate_equal : CandidateEquality[CandidateT] | None, optional
        Predicate for record and refinement alignment when scalar equality
        does not match the search space's contract.

    Notes
    -----
    A record must name the evaluated candidate. Its request may point to the
    source or to the evaluated point, with the same proposal ID and evaluation
    spec. Feedback uses the source proposal. Custom record types must already
    supply it because only the built-in records can be projected automatically.
    Keep candidate values stable for the lifetime of the result. After pickle
    transport, supply ``candidate_equal`` again to validate a changed binding.
    """

    request: EvaluationRequest[CandidateT]
    payload: PayloadT_co
    evaluation_count: int = 1
    refinement: CandidateRefinement[CandidateT] | None = None
    kernel_diagnostics: KernelDiagnostics | None = None
    # Keep this InitVar so dataclasses.replace(..., candidate_equal=...) can
    # revalidate after pickle intentionally strips non-serializable predicates.
    candidate_equal: InitVar[CandidateEquality[CandidateT] | None] = None
    _candidate_equal: CandidateEquality[CandidateT] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _candidate_equal_required: bool = field(
        default=False,
        repr=False,
        compare=False,
    )
    _alignment: ValidatedSuccessAlignment[CandidateT] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(
        self, candidate_equal: CandidateEquality[CandidateT] | None
    ) -> None:
        """Check candidate ownership before any record can lose its request."""
        object.__setattr__(self, "__orig_class__", None)
        if candidate_equal is not None:
            object.__setattr__(self, "_candidate_equal", candidate_equal)
            object.__setattr__(self, "_candidate_equal_required", True)
            object.__setattr__(self, "_alignment", None)

        if type(self.request) is not EvaluationRequest:
            msg = "request must be an EvaluationRequest"
            raise TypeError(msg)

        if type(self.evaluation_count) is not int:
            msg = "evaluation_count must be int"
            raise TypeError(msg)

        if self.evaluation_count < 0:
            msg = "evaluation_count must be non-negative"
            raise ValueError(msg)

        if (
            self.kernel_diagnostics is not None
            and type(self.kernel_diagnostics) is not KernelDiagnostics
        ):
            msg = "kernel_diagnostics must be a KernelDiagnostics"
            raise TypeError(msg)

        refinement = self.refinement
        if refinement is not None and type(refinement) is not CandidateRefinement:
            msg = "refinement must be a CandidateRefinement"
            raise TypeError(msg)

        object.__setattr__(self, "_alignment", self._validated_alignment())

    @property
    def _predicate_stripped(self) -> bool:
        return self._candidate_equal is None and self._candidate_equal_required

    def _validated_alignment(self) -> ValidatedSuccessAlignment[CandidateT] | None:
        """Check the current payload before copying or transporting its evidence."""
        refinement = self.refinement
        record = (
            self.payload
            if _is_request_aligned_payload_in_candidate_domain(
                self.payload, self.candidate
            )
            else None
        )
        prior = self._alignment
        if (
            record is None
            and prior is not None
            and prior.record is not None
            and prior.record is self.payload
        ):
            msg = "success payload lost its validated record fields"
            raise TypeError(msg)
        if refinement is None and record is None:
            return None

        same_relation = (
            prior is not None
            and prior.request is self.request
            and prior.refinement is refinement
        )
        if (
            same_relation
            and prior is not None
            and prior._covers_record(
                record, predicate_stripped=self._predicate_stripped
            )
        ):
            return prior

        if self._predicate_stripped and (
            (refinement is not None and not same_relation) or record is not None
        ):
            msg = "candidate_equal is required to revalidate changed success alignment"
            raise TypeError(msg)

        if refinement is not None and not same_relation:
            require_matching_refined_candidate(
                record_candidate=self.candidate,
                refined_candidate=refinement.refined_candidate,
                mismatch_message="refinement refined_candidate must match the success request candidate",
                candidate_equal=self._candidate_equal,
            )

        binding = None if record is None else _record_binding(record)
        return ValidatedSuccessAlignment(
            request=self.request,
            refinement=refinement,
            record=record,
            binding=binding,
            projects_source=binding is not None and self._validate_record(binding),
        )

    def _record_mismatch(self, record: EvaluationRecord[CandidateT]) -> str | None:
        """Check facts shared by records at either end of a refinement."""
        if not self._matches(record.candidate, self.candidate):
            return "success payload candidate must match the success request candidate"
        if not _same_request_metadata(self.request, record.request):
            return "success payload request must match the success request"
        return None

    def _validate_record(self, record: EvaluationRecord[CandidateT]) -> bool:
        """Accept a source or evaluated request; only the former is ready for feedback."""
        msg = self._record_mismatch(record)
        if msg is not None:
            raise ValueError(msg)

        request = record.request
        if self.refinement is not None:
            if self._matches(request.candidate, self.refinement.source_candidate):
                return True
            if self._matches(request.candidate, self.candidate):
                return False
            msg = "success payload request candidate must match refinement source candidate or evaluated candidate"
            raise ValueError(msg)

        if not self._matches(request.candidate, self.candidate):
            msg = "refinement is required when record request candidate differs from the evaluated candidate"
            raise ValueError(msg)
        return True

    def _matches(self, left: CandidateT, right: CandidateT) -> bool:
        return left is right or candidates_match(
            left, right, candidate_equal=self._candidate_equal
        )

    @staticmethod
    def from_scalar_observation(
        *,
        observation: Observation[ScalarObservationCandidateT],
        request: EvaluationRequest[ScalarObservationCandidateT] | None = None,
        evaluation_count: int = 1,
        refinement: CandidateRefinement[ScalarObservationCandidateT] | None = None,
        kernel_diagnostics: KernelDiagnostics | None = None,
        candidate_equal: CandidateEquality[ScalarObservationCandidateT] | None = None,
    ) -> "EvaluationSuccess[ScalarObservationCandidateT, ObservationPayload]":
        """Normalize a scalar observation into a request-owned success.

        Parameters
        ----------
        observation : Observation[CandidateT]
            Legacy scalar observation whose scalar value fields become the
            request-free payload.
        request : EvaluationRequest[CandidateT] | None, optional
            Request at the evaluated point. If omitted, bind the observation's
            ID and spec to its evaluated candidate.
        evaluation_count : int, default=1
            Logical evaluation cost consumed by the successful attempt.
        refinement : CandidateRefinement[CandidateT] | None, optional
            Optional execution-side provenance for candidate refinement.
        kernel_diagnostics : KernelDiagnostics | None, optional
            Optional diagnostics emitted by the producing kernel episode.
        candidate_equal : CandidateEquality[CandidateT] | None, optional
            Explicit equality predicate used to validate request and refinement
            alignment.

        Returns
        -------
        EvaluationSuccess[CandidateT, ObservationPayload]
            Canonical success carrying a request-free scalar payload.

        Raises
        ------
        TypeError
            If the input is not an observation or equality is ambiguous.
        ValueError
            If the observation's candidate, request or metadata contradicts
            the supplied request or refinement.
        """
        _require_scalar_observation(observation)
        success = EvaluationSuccess(
            request=observation.request.at_candidate(observation.candidate)
            if request is None
            else request,
            payload=observation,
            evaluation_count=evaluation_count,
            refinement=refinement,
            kernel_diagnostics=kernel_diagnostics,
            candidate_equal=candidate_equal,
        )
        return success.with_payload(
            ObservationPayload(
                value=observation.value,
                score=observation.score,
                elapsed_seconds=observation.elapsed_seconds,
            )
        )

    @property
    def source_proposal(self) -> Proposal[CandidateT]:
        """Return the proposal before any evaluation-side transformation.

        Returns
        -------
        Proposal[CandidateT]
            Proposal to match against the issued slot and use for feedback.
        """
        if self.refinement is None:
            return self.request.proposal
        return Proposal(
            candidate=self.refinement.source_candidate, proposal_id=self.proposal_id
        )

    @property
    def candidate(self) -> CandidateT:
        """Return the candidate carried by the successful request.

        Returns
        -------
        CandidateT
            Candidate that produced :attr:`payload`.
        """
        return self.request.candidate

    @property
    def proposal(self) -> Proposal[CandidateT]:
        """Return the proposal compatibility view.

        Returns
        -------
        Proposal[CandidateT]
            Proposal owned by :attr:`request`.
        """
        return self.request.proposal

    @property
    def proposal_id(self) -> str | None:
        """Return the optional proposal identifier for the successful request.

        Returns
        -------
        str | None
            Proposal identifier carried by the successful request, if present.
        """
        return self.request.proposal_id

    def scalar_observation(self) -> Observation[CandidateT]:
        """Project a scalar success into an observation compatibility record.

        Returns
        -------
        Observation[CandidateT]
            Request-aligned scalar observation derived from either an
            ``ObservationPayload`` or a legacy ``Observation`` payload.

        Raises
        ------
        TypeError
            If the payload is not scalar or its alignment cannot be checked.
        ValueError
            If the record no longer matches this success.
        """
        payload = validated_success_payload(self)
        if isinstance(payload, (Observation, ObservationPayload)):
            return Observation(
                proposal=self.source_proposal,
                proposal_evaluation_spec=self.request.proposal_evaluation_spec,
                candidate=self.request.candidate,
                value=payload.value,
                score=payload.score,
                elapsed_seconds=payload.elapsed_seconds,
            )
        msg = "success payload is not scalar"
        raise TypeError(msg)

    def vector_record(self) -> ObjectiveVectorRecord[CandidateT]:
        """Project vector values at the evaluated point onto the issued proposal.

        Returns
        -------
        ObjectiveVectorRecord[CandidateT]
            Record with the original proposal ID and spec, evaluated candidate,
            objective values, scores and elapsed time.

        Raises
        ------
        TypeError
            If the payload is not vector-valued or its alignment cannot be checked.
        ValueError
            If the record no longer matches this success.
        """
        payload = validated_success_payload(self)
        if isinstance(payload, (ObjectiveVectorPayload, ObjectiveVectorRecord)):
            return ObjectiveVectorRecord(
                proposal=self.source_proposal,
                proposal_evaluation_spec=self.request.proposal_evaluation_spec,
                candidate=self.candidate,
                objective_values=payload.objective_values,
                objective_scores=payload.objective_scores,
                elapsed_seconds=payload.elapsed_seconds,
            )
        msg = "success payload is not vector-valued"
        raise TypeError(msg)

    def can_materialize_record_payload(
        self,
        payload: object,
    ) -> TypeGuard[RequestAlignedEvaluationRecord[CandidateT]]:
        """Return whether ``payload`` can be reused as this success's record.

        Parameters
        ----------
        payload : object
            Candidate payload to inspect.

        Returns
        -------
        bool
            ``True`` when ``payload`` is already request-aligned to this success
            under the success's stored or prevalidated candidate-equality
            contract.
        """
        if not _is_request_aligned_payload_in_candidate_domain(
            payload,
            self.request.candidate,
        ):
            return False

        if self._alignment is not None and self._alignment._covers_record(
            payload, predicate_stripped=self._predicate_stripped
        ):
            return self._alignment.projects_source
        if self._predicate_stripped:
            return False
        binding = _record_binding(payload)
        return self._record_mismatch(binding) is None and self._matches(
            binding.request.candidate, self.source_proposal.candidate
        )

    def with_payload(
        self,
        payload: ProjectedPayloadT,
        *,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> "EvaluationSuccess[CandidateT, ProjectedPayloadT]":
        """Return this success with a different payload representation.

        Parameters
        ----------
        payload : ProjectedPayloadT
            Replacement payload that still describes the same successful
            request. Metadata such as evaluation cost, refinement provenance,
            diagnostics, and cached refinement-validation state is preserved.
        candidate_equal : CandidateEquality[CandidateT] | None, optional
            Equality predicate used when the replacement payload requires
            revalidating candidate alignment after a pickle round-trip stripped
            the stored predicate.

        Returns
        -------
        EvaluationSuccess[CandidateT, ProjectedPayloadT]
            Success carrying ``payload`` with the original request and metadata.
        """
        return EvaluationSuccess(
            request=self.request,
            payload=payload,
            evaluation_count=self.evaluation_count,
            refinement=self.refinement,
            kernel_diagnostics=self.kernel_diagnostics,
            candidate_equal=candidate_equal,
            _candidate_equal=self._candidate_equal,
            _candidate_equal_required=self._candidate_equal_required,
            _alignment=self._alignment,
        )

    def as_record_success(
        self,
    ) -> "EvaluationSuccess[CandidateT, RequestAlignedEvaluationRecord[CandidateT]]":
        """Materialize feedback from this success without new candidate evidence.

        Returns
        -------
        EvaluationSuccess[CandidateT, RequestAlignedEvaluationRecord[CandidateT]]
            The same evaluation with a record addressing the issued proposal.
            Unlike an external replacement, this projection needs no new
            candidate comparison after transport.

        Raises
        ------
        TypeError
            If the payload has no built-in projection and is not already a
            record for the source proposal.
        """
        record = materialize_success_record(self)
        # The projector either reused a validated source record or built it
        # from these exact owners. Do not grant that trust to with_payload.
        return EvaluationSuccess(
            request=self.request,
            payload=record,
            evaluation_count=self.evaluation_count,
            refinement=self.refinement,
            kernel_diagnostics=self.kernel_diagnostics,
            _candidate_equal=self._candidate_equal,
            _candidate_equal_required=self._candidate_equal_required,
            _alignment=(
                self._alignment
                if record is self.payload
                else ValidatedSuccessAlignment(
                    request=self.request,
                    refinement=self.refinement,
                    record=record,
                    binding=_record_binding(record),
                    projects_source=True,
                )
            ),
        )

    def with_kernel_diagnostics(
        self,
        kernel_diagnostics: KernelDiagnostics | None,
        *,
        candidate_equal: CandidateEquality[CandidateT] | None = None,
    ) -> "EvaluationSuccess[CandidateT, PayloadT_co]":
        """Return this success with replacement kernel diagnostics.

        Parameters
        ----------
        kernel_diagnostics : KernelDiagnostics | None
            Replacement diagnostics for the same successful request and payload.
        candidate_equal : CandidateEquality[CandidateT] | None, optional
            Equality predicate used when refinement alignment must be
            revalidated after a pickle round-trip stripped the stored predicate.

        Returns
        -------
        EvaluationSuccess[CandidateT, PayloadT]
            Success carrying ``kernel_diagnostics`` with request ownership,
            payload, evaluation cost, and refinement provenance preserved.
        """
        return EvaluationSuccess(
            request=self.request,
            payload=self.payload,
            evaluation_count=self.evaluation_count,
            refinement=self.refinement,
            kernel_diagnostics=kernel_diagnostics,
            candidate_equal=candidate_equal,
            _candidate_equal=self._candidate_equal,
            _candidate_equal_required=self._candidate_equal_required,
            _alignment=self._alignment,
        )

    def _pickle_state(self) -> EvaluationSuccessPickleState[CandidateT, PayloadT_co]:
        """Return pickle state without serializing candidate equality callables."""
        return (
            self.request,
            self.payload,
            self.evaluation_count,
            self.refinement,
            self.kernel_diagnostics,
            self._candidate_equal_required,
            self._validated_alignment(),
        )

    def _restore_pickle_state(
        self,
        state: EvaluationSuccessPickleState[CandidateT, PayloadT_co],
    ) -> None:
        """Recheck accounting and reuse evidence only for the same owners."""
        request, payload, cost, refinement, diagnostics, required, alignment = state
        self.__init__(
            request=request,
            payload=payload,
            evaluation_count=cost,
            refinement=refinement,
            kernel_diagnostics=diagnostics,
            _candidate_equal_required=required,
            _alignment=alignment,
        )


def _require_scalar_observation(observation: object) -> None:
    """Require the public scalar-observation factory input to be an Observation."""
    if type(observation) is not Observation:
        msg = "observation must be an Observation"
        raise TypeError(msg)


type.__setattr__(
    EvaluationSuccess,
    "__getstate__",
    EvaluationSuccess.__dict__["_pickle_state"],
)
type.__setattr__(
    EvaluationSuccess,
    "__setstate__",
    EvaluationSuccess.__dict__["_restore_pickle_state"],
)


EvaluationAttempt: TypeAlias = (
    EvaluationSuccess[CandidateT, PayloadT_co] | EvaluationFailure[CandidateT]
)


def _is_evaluation_success(
    attempt: EvaluationAttempt[CandidateT, PayloadT_co],
) -> TypeGuard[EvaluationSuccess[CandidateT, PayloadT_co]]:
    return type(attempt) is EvaluationSuccess


def _is_evaluation_failure(
    attempt: EvaluationAttempt[CandidateT, PayloadT_co],
) -> TypeGuard[EvaluationFailure[CandidateT]]:
    return type(attempt) is EvaluationFailure


def _is_request_aligned_payload_in_candidate_domain(
    payload: object,
    candidate: CandidateT,
) -> TypeGuard[RequestAlignedEvaluationRecord[CandidateT]]:
    """Narrow an erased payload generic after caller-side candidate alignment."""
    _ = candidate
    return is_request_aligned_record(payload)


def validated_success_payload(
    success: EvaluationSuccess[CandidateT, PayloadT_co],
) -> PayloadT_co:
    """Check record ownership before a projection or selection drops it.

    Parameters
    ----------
    success : EvaluationSuccess[CandidateT, PayloadT]
        Attempt whose values are about to be read independently of its record.

    Returns
    -------
    PayloadT
        Original payload, after checking any record fields on custom types.

    Raises
    ------
    TypeError
        If the record lost a required field or needs a new equality predicate.
    ValueError
        If the record no longer matches the success.
    """
    payload = success.payload
    if (
        type(payload) is not ObservationPayload
        and type(payload) is not ObjectiveVectorPayload
    ):
        _ = success._validated_alignment()
    return payload


def materialize_success_record(
    success: EvaluationSuccess[CandidateT, object],
) -> RequestAlignedEvaluationRecord[CandidateT]:
    """Project one successful attempt into a request-aligned record.

    Parameters
    ----------
    success : EvaluationSuccess[CandidateT, PayloadT]
        Canonical successful attempt to project.

    Returns
    -------
    RequestAlignedEvaluationRecord
        Request-aligned record suitable for run-method feedback and reports.

    Raises
    ------
    TypeError
        If the payload cannot be projected into a request-aligned record.
    """
    payload = success.payload
    if type(payload) is ObservationPayload:
        return success.scalar_observation()
    if type(payload) is ObjectiveVectorPayload:
        return success.vector_record()
    if success.can_materialize_record_payload(payload):
        return payload
    if type(payload) is Observation:
        return success.scalar_observation()
    if type(payload) is ObjectiveVectorRecord:
        return success.vector_record()

    msg = "success payload cannot be materialized as a request-aligned record"
    raise TypeError(msg)


@overload
def materialize_success_records(
    successes: Sequence[EvaluationSuccess[CandidateT, ObservationPayload]],
) -> tuple[Observation[CandidateT], ...]: ...


@overload
def materialize_success_records(
    successes: Sequence[EvaluationSuccess[CandidateT, ObjectiveVectorPayload]],
) -> tuple[ObjectiveVectorRecord[CandidateT], ...]: ...


@overload
def materialize_success_records(
    successes: Sequence[
        EvaluationSuccess[CandidateT, RequestAlignedEvaluationRecord[CandidateT]]
    ],
) -> tuple[RequestAlignedEvaluationRecord[CandidateT], ...]: ...


@overload
def materialize_success_records(
    successes: Sequence[EvaluationSuccess[CandidateT, RecordPayloadT]],
) -> tuple[RecordPayloadT, ...]: ...


def materialize_success_records(
    successes: Sequence[EvaluationSuccess[CandidateT, object]],
) -> tuple[RequestAlignedEvaluationRecord[object], ...]:
    """Project successful attempts into request-aligned records."""
    return tuple(materialize_success_record(success) for success in successes)


@dataclass(frozen=True, slots=True, init=False)
class EvaluationAttemptBatch(
    FrozenGenericSlotsCompat,
    Generic[CandidateT, PayloadT_co],
):
    """Ordered request-slot batch of successful and failed attempts.

    Parameters
    ----------
    attempts : Sequence[EvaluationAttempt[CandidateT, PayloadT]]
        Attempt slots in the same order as the evaluated request batch. Each
        slot is exactly one :class:`EvaluationSuccess` or
        :class:`EvaluationFailure`.
    """

    attempts: tuple[EvaluationAttempt[CandidateT, PayloadT_co], ...]
    _requests_cache: tuple[EvaluationRequest[CandidateT], ...] | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _successes_cache: tuple[EvaluationSuccess[CandidateT, PayloadT_co], ...] | None = (
        field(
            init=False,
            repr=False,
            compare=False,
            default=None,
        )
    )
    _failures_cache: tuple[EvaluationFailure[CandidateT], ...] | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _success_indices_cache: tuple[int, ...] | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _failure_indices_cache: tuple[int, ...] | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _payloads_cache: tuple[PayloadT_co, ...] | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _evaluation_count_cache: int | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _has_failures_cache: bool | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )

    def __init__(
        self,
        *,
        attempts: Iterable[EvaluationAttempt[CandidateT, PayloadT_co]],
    ) -> None:
        """Create one ordered attempt batch.

        Parameters
        ----------
        attempts : Iterable[EvaluationAttempt[CandidateT, PayloadT]]
            Ordered attempt slots. Empty batches are valid and represent an
            empty request batch.
        """
        object.__setattr__(self, "__orig_class__", None)
        object.__setattr__(self, "attempts", tuple(attempts))
        object.__setattr__(self, "_requests_cache", None)
        object.__setattr__(self, "_successes_cache", None)
        object.__setattr__(self, "_failures_cache", None)
        object.__setattr__(self, "_success_indices_cache", None)
        object.__setattr__(self, "_failure_indices_cache", None)
        object.__setattr__(self, "_payloads_cache", None)
        object.__setattr__(self, "_evaluation_count_cache", None)
        object.__setattr__(self, "_has_failures_cache", None)
        self.__post_init__()

    def __post_init__(self) -> None:
        """Validate that each slot is one closed attempt variant."""
        for attempt in self.attempts:
            if not _is_evaluation_success(attempt) and not _is_evaluation_failure(
                attempt
            ):
                msg = "attempts must contain EvaluationSuccess or EvaluationFailure"
                raise TypeError(msg)

    @classmethod
    def from_single_request_attempts(
        cls,
        attempts: Iterable["EvaluationAttemptBatch[CandidateT, PayloadT_co]"],
    ) -> "EvaluationAttemptBatch[CandidateT, PayloadT_co]":
        """Merge one-slot attempt batches into one ordered attempt batch.

        Parameters
        ----------
        attempts : Iterable[EvaluationAttemptBatch[CandidateT, PayloadT]]
            Attempt batches that each represent exactly one request slot.

        Returns
        -------
        EvaluationAttemptBatch[CandidateT, PayloadT]
            Ordered aggregate preserving the input attempt order.

        Raises
        ------
        TypeError
            If ``attempts`` contains non-``EvaluationAttemptBatch`` values.
        ValueError
            If any input batch contains more or fewer than one request slot.
        """

        def merged_attempts() -> Iterator[EvaluationAttempt[CandidateT, PayloadT_co]]:
            for attempt_batch in attempts:
                if type(attempt_batch) is not EvaluationAttemptBatch:
                    msg = "attempts must contain EvaluationAttemptBatch values"
                    raise TypeError(msg)
                if attempt_batch.attempt_count != 1:
                    msg = "each merged attempt must contain exactly one request"
                    raise ValueError(msg)
                yield attempt_batch.attempts[0]

        return cls(attempts=merged_attempts())

    @classmethod
    def concatenate(
        cls,
        batches: Sequence["EvaluationAttemptBatch[CandidateT, PayloadT_co]"],
    ) -> "EvaluationAttemptBatch[CandidateT, PayloadT_co]":
        """Concatenate ordered attempt batches.

        Parameters
        ----------
        batches : Sequence[EvaluationAttemptBatch[CandidateT, PayloadT]]
            Attempt batches to concatenate in order.

        Returns
        -------
        EvaluationAttemptBatch[CandidateT, PayloadT]
            Ordered aggregate preserving each batch's local slot order.

        Raises
        ------
        TypeError
            If ``batches`` contains non-``EvaluationAttemptBatch`` values.
        """
        attempts: list[EvaluationAttempt[CandidateT, PayloadT_co]] = []
        for batch in batches:
            if type(batch) is not EvaluationAttemptBatch:
                msg = "batches must contain EvaluationAttemptBatch values"
                raise TypeError(msg)
            attempts.extend(batch.attempts)

        return cls(attempts=tuple(attempts))

    @property
    def attempt_count(self) -> int:
        """Return the number of request slots in the batch.

        Returns
        -------
        int
            Number of evaluation attempts represented by this batch.
        """
        return len(self.attempts)

    @property
    def requests(self) -> tuple[EvaluationRequest[CandidateT], ...]:
        """Return requests in attempt-slot order.

        Returns
        -------
        tuple[EvaluationRequest[CandidateT], ...]
            Requests owned by each attempt slot.
        """
        cached_requests = self._requests_cache
        if cached_requests is None:
            cached_requests = tuple(attempt.request for attempt in self.attempts)
            object.__setattr__(self, "_requests_cache", cached_requests)
        return cached_requests

    @property
    def successes(self) -> tuple[EvaluationSuccess[CandidateT, PayloadT_co], ...]:
        """Return successful attempts in slot order.

        Returns
        -------
        tuple[EvaluationSuccess[CandidateT, PayloadT], ...]
            Successful attempts only.
        """
        cached_successes = self._successes_cache
        if cached_successes is None:
            cached_successes = tuple(
                attempt for attempt in self.attempts if _is_evaluation_success(attempt)
            )
            object.__setattr__(self, "_successes_cache", cached_successes)
        return cached_successes

    @property
    def failures(self) -> tuple[EvaluationFailure[CandidateT], ...]:
        """Return failed attempts in slot order.

        Returns
        -------
        tuple[EvaluationFailure[CandidateT], ...]
            Failed attempts only.
        """
        cached_failures = self._failures_cache
        if cached_failures is None:
            cached_failures = tuple(
                attempt for attempt in self.attempts if _is_evaluation_failure(attempt)
            )
            object.__setattr__(self, "_failures_cache", cached_failures)
        return cached_failures

    @property
    def success_indices(self) -> tuple[int, ...]:
        """Return request-slot indices for successful attempts.

        Returns
        -------
        tuple[int, ...]
            Indices whose attempt slot is an :class:`EvaluationSuccess`.
        """
        cached_indices = self._success_indices_cache
        if cached_indices is None:
            cached_indices = tuple(
                index
                for index, attempt in enumerate(self.attempts)
                if _is_evaluation_success(attempt)
            )
            object.__setattr__(self, "_success_indices_cache", cached_indices)
        return cached_indices

    @property
    def failure_indices(self) -> tuple[int, ...]:
        """Return request-slot indices for failed attempts.

        Returns
        -------
        tuple[int, ...]
            Indices whose attempt slot is an :class:`EvaluationFailure`.
        """
        cached_indices = self._failure_indices_cache
        if cached_indices is None:
            cached_indices = tuple(
                index
                for index, attempt in enumerate(self.attempts)
                if _is_evaluation_failure(attempt)
            )
            object.__setattr__(self, "_failure_indices_cache", cached_indices)
        return cached_indices

    @property
    def payloads(self) -> tuple[PayloadT_co, ...]:
        """Return successful payloads in slot order.

        Returns
        -------
        tuple[PayloadT, ...]
            Request-free payloads carried by successful attempts.
        """
        cached_payloads = self._payloads_cache
        if cached_payloads is None:
            cached_payloads = tuple(success.payload for success in self.successes)
            object.__setattr__(self, "_payloads_cache", cached_payloads)
        return cached_payloads

    @property
    def evaluation_count(self) -> int:
        """Return total logical evaluation cost for all attempts.

        Returns
        -------
        int
            Sum of success and failure evaluation counts.
        """
        cached_evaluation_count = self._evaluation_count_cache
        if cached_evaluation_count is None:
            cached_evaluation_count = sum(
                attempt.evaluation_count for attempt in self.attempts
            )
            object.__setattr__(
                self,
                "_evaluation_count_cache",
                cached_evaluation_count,
            )
        return cached_evaluation_count

    @property
    def has_failures(self) -> bool:
        """Return whether the batch contains failed attempts.

        Returns
        -------
        bool
            ``True`` when at least one attempt failed.
        """
        cached_has_failures = self._has_failures_cache
        if cached_has_failures is None:
            cached_has_failures = any(
                _is_evaluation_failure(attempt) for attempt in self.attempts
            )
            object.__setattr__(self, "_has_failures_cache", cached_has_failures)
        return cached_has_failures

    def single_success_or_none(
        self,
    ) -> EvaluationSuccess[CandidateT, PayloadT_co] | None:
        """Return the successful attempt from a one-slot batch.

        Returns
        -------
        EvaluationSuccess[CandidateT, PayloadT] | None
            The single successful attempt, or ``None`` when the only slot
            failed.

        Raises
        ------
        ValueError
            If the batch does not represent exactly one request slot.
        RuntimeError
            If the one-slot invariant is internally inconsistent.
        """
        if self.attempt_count != 1:
            msg = "single success view requires exactly one request"
            raise ValueError(msg)

        attempt = self.attempts[0]
        if _is_evaluation_success(attempt):
            return attempt
        if _is_evaluation_failure(attempt):
            return None

        msg = "single request attempt must contain one success or one failure"
        raise RuntimeError(msg)


@overload
def materialize_attempt_batch_records(
    attempts: EvaluationAttemptBatch[CandidateT, ObservationPayload],
) -> EvaluationAttemptBatch[CandidateT, Observation[CandidateT]]: ...


@overload
def materialize_attempt_batch_records(
    attempts: EvaluationAttemptBatch[CandidateT, ObjectiveVectorPayload],
) -> EvaluationAttemptBatch[CandidateT, ObjectiveVectorRecord[CandidateT]]: ...


@overload
def materialize_attempt_batch_records(
    attempts: EvaluationAttemptBatch[
        CandidateT,
        RequestAlignedEvaluationRecord[CandidateT],
    ],
) -> EvaluationAttemptBatch[CandidateT, RequestAlignedEvaluationRecord[CandidateT]]: ...


@overload
def materialize_attempt_batch_records(
    attempts: EvaluationAttemptBatch[CandidateT, RecordPayloadT],
) -> EvaluationAttemptBatch[CandidateT, RecordPayloadT]: ...


def materialize_attempt_batch_records(
    attempts: EvaluationAttemptBatch[CandidateT, object],
) -> EvaluationAttemptBatch[CandidateT, RequestAlignedEvaluationRecord[object]]:
    """Project successful attempt payloads into request-aligned records.

    Parameters
    ----------
    attempts : EvaluationAttemptBatch[CandidateT, MaterializableEvaluationPayload[CandidateT]]
        Ordered attempt batch whose successes carry request-free scalar/vector
        payloads or existing request-aligned compatibility records.

    Returns
    -------
    EvaluationAttemptBatch[CandidateT, RequestAlignedEvaluationRecord]
        Attempt batch with the same request slots and failures, but with every
        success payload materialized for run-method feedback and terminal
        record surfaces.
    """
    materialized_attempts: list[
        EvaluationSuccess[CandidateT, RequestAlignedEvaluationRecord[object]]
        | EvaluationFailure[CandidateT]
    ] = []
    for attempt in attempts.attempts:
        if _is_evaluation_failure(attempt):
            materialized_attempts.append(attempt)
            continue
        if _is_evaluation_success(attempt):
            materialized_attempts.append(attempt.as_record_success())
            continue

        msg = "attempt batch contains an unknown attempt variant"
        raise TypeError(msg)

    return EvaluationAttemptBatch(attempts=tuple(materialized_attempts))


class EvaluationAttemptMaterializer(
    Protocol[CandidateT, MaterializerPayloadT_contra, MaterializerRecordT_co]
):
    """Typed boundary that projects evaluator payload attempts into records.

    Notes
    -----
    This protocol owns the associated-type relation that the standalone
    materialization overloads cannot express for generic ``Study`` execution:
    one evaluator payload family maps to one run-method feedback record family.
    """

    def materialize_attempts(
        self,
        attempts: EvaluationAttemptBatch[CandidateT, MaterializerPayloadT_contra],
    ) -> EvaluationAttemptBatch[CandidateT, MaterializerRecordT_co]:
        """Project one ordered attempt batch into feedback records.

        Parameters
        ----------
        attempts : EvaluationAttemptBatch[CandidateT, MaterializerPayloadT]
            Evaluator or kernel attempt batch carrying request-owned payloads.

        Returns
        -------
        EvaluationAttemptBatch[CandidateT, MaterializerRecordT]
            Attempt batch with identical request/failure slots and materialized
            success records.
        """
        ...


@dataclass(frozen=True, slots=True)
class DefaultEvaluationAttemptMaterializer(
    Generic[CandidateT],
):
    """Default materializer for built-in scalar, vector, and record payloads."""

    @overload
    def materialize_attempts(
        self,
        attempts: EvaluationAttemptBatch[CandidateT, ObservationPayload],
    ) -> EvaluationAttemptBatch[CandidateT, Observation[CandidateT]]: ...

    @overload
    def materialize_attempts(
        self,
        attempts: EvaluationAttemptBatch[CandidateT, ObjectiveVectorPayload],
    ) -> EvaluationAttemptBatch[CandidateT, ObjectiveVectorRecord[CandidateT]]: ...

    @overload
    def materialize_attempts(
        self,
        attempts: EvaluationAttemptBatch[
            CandidateT,
            RequestAlignedEvaluationRecord[CandidateT],
        ],
    ) -> EvaluationAttemptBatch[
        CandidateT, RequestAlignedEvaluationRecord[CandidateT]
    ]: ...

    def materialize_attempts(
        self,
        attempts: (
            EvaluationAttemptBatch[CandidateT, ObservationPayload]
            | EvaluationAttemptBatch[CandidateT, ObjectiveVectorPayload]
            | EvaluationAttemptBatch[
                CandidateT,
                RequestAlignedEvaluationRecord[CandidateT],
            ]
        ),
    ) -> EvaluationAttemptBatch[CandidateT, RequestAlignedEvaluationRecord[object]]:
        """Project one ordered attempt batch with the default artifact rules.

        Parameters
        ----------
        attempts : EvaluationAttemptBatch[CandidateT, MaterializableEvaluationPayload[CandidateT]]
            Attempt batch whose successes carry built-in scalar/vector payloads
            or already request-aligned records.

        Returns
        -------
        EvaluationAttemptBatch[CandidateT, RequestAlignedEvaluationRecord[object]]
            Request-aligned record attempts suitable for run-method feedback.
        """
        return materialize_attempt_batch_records(attempts)
