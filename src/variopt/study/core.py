"""Thin public facade for optimization runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, overload

from typing_extensions import TypeVar

from variopt.generic_runtime import (
    FrozenGenericSlotsCompat,
    install_frozen_generic_slots_pickle,
)

from ..artifacts import (
    DefaultEvaluationAttemptMaterializer,
    EvaluationAttemptBatch,
    EvaluationAttemptMaterializer,
    ObjectiveVectorPayload,
    ObjectiveVectorRecord,
    Observation,
    ObservationPayload,
    Proposal,
    RunReport,
    RunResult,
)
from ..artifacts.records import RequestAlignedEvaluationRecord
from ..execution import (
    STALE_ASYNC_EXECUTION_MODEL,
    SYNC_BATCH_EXECUTION_MODEL,
    ExecutionModel,
)
from ..kernel import DirectKernel, Kernel, ProposalBatchQuery
from ..methods import RunMethod
from ..problem import Problem
from ..typevars import CandidateT, RunMethodStateT
from .common import (
    StudyEvaluationPayload,
    StudyEvaluator,
    StudyPayloadT,
    StudyRecordT,
)
from .exact_async.artifacts import (
    StudyExactAsyncStepResumeHandle,
)
from .exact_async.orchestration import (
    open_exact_async_step_session as open_exact_async_step_session_for_study,
)
from .exact_async.orchestration import (
    resume_exact_async_step_session as resume_exact_async_step_session_for_study,
)
from .exact_async.session import StudyExactAsyncStepSession
from .execution import materialize_scalar_run_result
from .execution import optimize as optimize_study
from .execution import run as run_study
from .execution import step as step_study
from .stale_async import run_stale_async

BoundaryT = TypeVar("BoundaryT")
ConstructorBoundaryT = TypeVar("ConstructorBoundaryT")
ConstructorCandidateT = TypeVar("ConstructorCandidateT")
ConstructorRunMethodStateT = TypeVar("ConstructorRunMethodStateT")
ConstructorPayloadT = TypeVar(
    "ConstructorPayloadT",
    bound=StudyEvaluationPayload,
)
ConstructorRecordT = TypeVar(
    "ConstructorRecordT",
    bound=RequestAlignedEvaluationRecord[object],
)


@dataclass(frozen=True, slots=True, init=False)
class Study(
    FrozenGenericSlotsCompat,
    Generic[BoundaryT, CandidateT, RunMethodStateT, StudyPayloadT, StudyRecordT],
):
    """User-facing facade for running an optimization study.

    Parameters
    ----------
    problem : Problem[BoundaryT, CandidateT, StudyPayloadT]
        Problem that defines the search space and evaluation semantics.
    run_method : RunMethod[RunMethodStateT, Proposal[CandidateT], StudyRecordT]
        Stateful optimizer that owns cross-step search memory.
    evaluator : StudyEvaluator[BoundaryT, CandidateT, StudyPayloadT]
        Execution backend that exposes native attempt-batch execution resources.
    kernel : Kernel[ProposalBatchQuery[BoundaryT, CandidateT, StudyPayloadT], EvaluationAttemptBatch[CandidateT, StudyPayloadT]] | None, optional
        Optional within-step refinement kernel. Defaults to
        :class:`~variopt.kernel.DirectKernel`.
    attempt_materializer : EvaluationAttemptMaterializer[CandidateT, StudyPayloadT, StudyRecordT] | None, optional
        Payload-to-record boundary used before run-method feedback.

    Notes
    -----
    ``Study`` is the main user entry point for running optimizers. It binds the
    problem, optimizer, evaluator, and optional kernel into a single execution
    object, then exposes sync, exact-async, and stale-async execution methods.
    """

    problem: Problem[BoundaryT, CandidateT, StudyPayloadT]
    run_method: RunMethod[
        RunMethodStateT,
        Proposal[CandidateT],
        StudyRecordT,
    ]
    evaluator: StudyEvaluator[BoundaryT, CandidateT, StudyPayloadT]
    kernel: Kernel[
        ProposalBatchQuery[BoundaryT, CandidateT, StudyPayloadT],
        EvaluationAttemptBatch[CandidateT, StudyPayloadT],
    ]
    attempt_materializer: EvaluationAttemptMaterializer[
        CandidateT,
        StudyPayloadT,
        StudyRecordT,
    ]

    @overload
    def __init__(
        self: Study[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ConstructorRunMethodStateT,
            ObservationPayload,
            Observation[ConstructorCandidateT],
        ],
        *,
        problem: Problem[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ObservationPayload,
        ],
        run_method: RunMethod[
            ConstructorRunMethodStateT,
            Proposal[ConstructorCandidateT],
            Observation[ConstructorCandidateT],
        ],
        evaluator: StudyEvaluator[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ObservationPayload,
        ],
        kernel: Kernel[
            ProposalBatchQuery[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ObservationPayload,
            ],
            EvaluationAttemptBatch[ConstructorCandidateT, ObservationPayload],
        ]
        | None = None,
        attempt_materializer: None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Study[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ConstructorRunMethodStateT,
            ObjectiveVectorPayload,
            ObjectiveVectorRecord[ConstructorCandidateT],
        ],
        *,
        problem: Problem[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ObjectiveVectorPayload,
        ],
        run_method: RunMethod[
            ConstructorRunMethodStateT,
            Proposal[ConstructorCandidateT],
            ObjectiveVectorRecord[ConstructorCandidateT],
        ],
        evaluator: StudyEvaluator[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ObjectiveVectorPayload,
        ],
        kernel: Kernel[
            ProposalBatchQuery[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ObjectiveVectorPayload,
            ],
            EvaluationAttemptBatch[ConstructorCandidateT, ObjectiveVectorPayload],
        ]
        | None = None,
        attempt_materializer: None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Study[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ConstructorRunMethodStateT,
            ConstructorRecordT,
            ConstructorRecordT,
        ],
        *,
        problem: Problem[
            ConstructorBoundaryT, ConstructorCandidateT, ConstructorRecordT
        ],
        run_method: RunMethod[
            ConstructorRunMethodStateT,
            Proposal[ConstructorCandidateT],
            ConstructorRecordT,
        ],
        evaluator: StudyEvaluator[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ConstructorRecordT,
        ],
        kernel: Kernel[
            ProposalBatchQuery[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ConstructorRecordT,
            ],
            EvaluationAttemptBatch[ConstructorCandidateT, ConstructorRecordT],
        ]
        | None = None,
        attempt_materializer: None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Study[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ConstructorRunMethodStateT,
            ConstructorPayloadT,
            ConstructorRecordT,
        ],
        *,
        problem: Problem[
            ConstructorBoundaryT, ConstructorCandidateT, ConstructorPayloadT
        ],
        run_method: RunMethod[
            ConstructorRunMethodStateT,
            Proposal[ConstructorCandidateT],
            ConstructorRecordT,
        ],
        evaluator: StudyEvaluator[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ConstructorPayloadT,
        ],
        kernel: Kernel[
            ProposalBatchQuery[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ConstructorPayloadT,
            ],
            EvaluationAttemptBatch[ConstructorCandidateT, ConstructorPayloadT],
        ]
        | None = None,
        attempt_materializer: EvaluationAttemptMaterializer[
            ConstructorCandidateT,
            ConstructorPayloadT,
            ConstructorRecordT,
        ],
    ) -> None: ...

    def __init__(
        self: Study[
            ConstructorBoundaryT,
            ConstructorCandidateT,
            ConstructorRunMethodStateT,
            ConstructorPayloadT,
            ConstructorRecordT,
        ],
        *,
        problem: (
            Problem[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ObservationPayload,
            ]
            | Problem[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ObjectiveVectorPayload,
            ]
            | Problem[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ConstructorRecordT,
            ]
            | Problem[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ConstructorPayloadT,
            ]
        ),
        run_method: (
            RunMethod[
                ConstructorRunMethodStateT,
                Proposal[ConstructorCandidateT],
                Observation[ConstructorCandidateT],
            ]
            | RunMethod[
                ConstructorRunMethodStateT,
                Proposal[ConstructorCandidateT],
                ObjectiveVectorRecord[ConstructorCandidateT],
            ]
            | RunMethod[
                ConstructorRunMethodStateT,
                Proposal[ConstructorCandidateT],
                ConstructorRecordT,
            ]
        ),
        evaluator: (
            StudyEvaluator[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ObservationPayload,
            ]
            | StudyEvaluator[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ObjectiveVectorPayload,
            ]
            | StudyEvaluator[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ConstructorRecordT,
            ]
            | StudyEvaluator[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ConstructorPayloadT,
            ]
        ),
        kernel: Kernel[
            ProposalBatchQuery[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ObservationPayload,
            ],
            EvaluationAttemptBatch[ConstructorCandidateT, ObservationPayload],
        ]
        | Kernel[
            ProposalBatchQuery[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ObjectiveVectorPayload,
            ],
            EvaluationAttemptBatch[ConstructorCandidateT, ObjectiveVectorPayload],
        ]
        | Kernel[
            ProposalBatchQuery[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ConstructorRecordT,
            ],
            EvaluationAttemptBatch[ConstructorCandidateT, ConstructorRecordT],
        ]
        | Kernel[
            ProposalBatchQuery[
                ConstructorBoundaryT,
                ConstructorCandidateT,
                ConstructorPayloadT,
            ],
            EvaluationAttemptBatch[ConstructorCandidateT, ConstructorPayloadT],
        ]
        | None = None,
        attempt_materializer: (
            EvaluationAttemptMaterializer[
                ConstructorCandidateT,
                ConstructorPayloadT,
                ConstructorRecordT,
            ]
            | None
        ) = None,
    ) -> None:
        """Create a study over one problem and execution stack.

        Parameters
        ----------
        problem : Problem[BoundaryT, CandidateT, StudyPayloadT]
            Problem that defines candidate validity and evaluation semantics.
        run_method : RunMethod[RunMethodStateT, Proposal[CandidateT], StudyRecordT]
            Stateful optimizer that emits proposals and assimilates records.
        evaluator : StudyEvaluator[BoundaryT, CandidateT, StudyPayloadT]
            Execution backend that evaluates requests through native attempt
            batches or attempt sessions.
        kernel : Kernel[ProposalBatchQuery[BoundaryT, CandidateT, StudyPayloadT], EvaluationAttemptBatch[CandidateT, StudyPayloadT]] | None, optional
            Optional within-step refinement kernel.
        attempt_materializer : EvaluationAttemptMaterializer[CandidateT, StudyPayloadT, StudyRecordT] | None, optional
            Materializer used to project evaluator payload attempts into
            run-method feedback records. Defaults to the built-in scalar,
            vector, and same-record pass-through materializer. Custom
            payload-to-record mappings must provide an explicit materializer.
        """
        object.__setattr__(self, "problem", problem)
        object.__setattr__(self, "run_method", run_method)
        object.__setattr__(self, "evaluator", evaluator)
        object.__setattr__(
            self,
            "kernel",
            DirectKernel() if kernel is None else kernel,
        )
        object.__setattr__(
            self,
            "attempt_materializer",
            (
                DefaultEvaluationAttemptMaterializer()
                if attempt_materializer is None
                else attempt_materializer
            ),
        )

    def open_exact_async_step_session(
        self,
        state: RunMethodStateT,
        batch_size: int = 1,
    ) -> StudyExactAsyncStepSession[
        BoundaryT,
        CandidateT,
        RunMethodStateT,
        StudyPayloadT,
        StudyRecordT,
    ]:
        """Open a resumable exact-async step session.

        Parameters
        ----------
        state : RunMethodStateT
            Run-method state to advance.
        batch_size : int, default=1
            Number of proposals to ask for in the exact-async step.

        Returns
        -------
        StudyExactAsyncStepSession[BoundaryT, CandidateT, RunMethodStateT, StudyPayloadT, StudyRecordT]
            Open session that can be polled, suspended, resumed, and eventually
            committed back into the run method.
        """
        return open_exact_async_step_session_for_study(
            self,
            state,
            batch_size=batch_size,
        )

    def resume_exact_async_step_session(
        self,
        handle: StudyExactAsyncStepResumeHandle[
            CandidateT,
            RunMethodStateT,
            StudyPayloadT,
        ],
    ) -> StudyExactAsyncStepSession[
        BoundaryT,
        CandidateT,
        RunMethodStateT,
        StudyPayloadT,
        StudyRecordT,
    ]:
        """Resume a suspended exact-async step session.

        Parameters
        ----------
        handle : StudyExactAsyncStepResumeHandle[CandidateT, RunMethodStateT, StudyPayloadT]
            Resume handle produced when an exact-async session was suspended.

        Returns
        -------
        StudyExactAsyncStepSession[BoundaryT, CandidateT, RunMethodStateT, StudyPayloadT, StudyRecordT]
            Resumed session ready for further polling or completion.
        """
        return resume_exact_async_step_session_for_study(self, handle)

    def create_run_method_state(self) -> RunMethodStateT:
        """Create the canonical initial optimizer state.

        Returns
        -------
        RunMethodStateT
            Initial state produced by the configured run method.
        """
        return self.run_method.create_initial_state()

    def step(
        self,
        state: RunMethodStateT,
        batch_size: int = 1,
        *,
        execution_model: ExecutionModel = SYNC_BATCH_EXECUTION_MODEL,
    ) -> tuple[tuple[StudyRecordT, ...], RunMethodStateT]:
        """Run one ask/evaluate/tell step.

        Parameters
        ----------
        state : RunMethodStateT
            Run-method state to advance.
        batch_size : int, default=1
            Number of proposals to ask for in the step.
        execution_model : ExecutionModel, default=SYNC_BATCH_EXECUTION_MODEL
            Execution-model contract that controls completion and assimilation
            order.

        Returns
        -------
        tuple[tuple[StudyRecordT, ...], RunMethodStateT]
            Step records followed by the next run-method state.
        """
        return step_study(
            self,
            state,
            batch_size=batch_size,
            execution_model=execution_model,
        )

    def run(
        self,
        max_evaluations: int,
        batch_size: int = 1,
        *,
        execution_model: ExecutionModel = SYNC_BATCH_EXECUTION_MODEL,
        count_evaluation_cost: bool = True,
        initial_state: RunMethodStateT | None = None,
        stop_at_checkpoint_boundary: bool = False,
    ) -> tuple[RunReport[CandidateT, StudyRecordT], RunMethodStateT]:
        """Run the study until the evaluation budget is exhausted.

        Parameters
        ----------
        max_evaluations : int
            Evaluation budget for the run. With the default
            ``count_evaluation_cost=True``, this budget is charged against
            reported logical ``evaluation_count`` values, including inner
            kernel work and recorded evaluation failures. With
            ``count_evaluation_cost=False``, it counts attempt slots instead.
            In stale-async runs, submitted slots count even before they complete.
        batch_size : int, default=1
            Number of proposals to ask for per logical step.
        execution_model : ExecutionModel, default=SYNC_BATCH_EXECUTION_MODEL
            Execution-model contract that controls completion and assimilation
            order.
        count_evaluation_cost : bool, default=True
            Whether to consume budget using reported logical evaluation cost
            instead of attempt-slot count.
        initial_state : RunMethodStateT | None, optional
            Optional run-method state to start from.
        stop_at_checkpoint_boundary : bool, default=False
            Whether to return a checkpoint-safe terminal state boundary.

        Returns
        -------
        tuple[RunReport[CandidateT, StudyRecordT], RunMethodStateT]
            Terminal run report followed by the final run-method state.
        """
        if execution_model == STALE_ASYNC_EXECUTION_MODEL:
            return run_stale_async(
                self,
                max_evaluations=max_evaluations,
                batch_size=batch_size,
                count_evaluation_cost=count_evaluation_cost,
                initial_state=initial_state,
                stop_at_checkpoint_boundary=stop_at_checkpoint_boundary,
            )

        return run_study(
            self,
            max_evaluations=max_evaluations,
            batch_size=batch_size,
            execution_model=execution_model,
            count_evaluation_cost=count_evaluation_cost,
            initial_state=initial_state,
            stop_at_checkpoint_boundary=stop_at_checkpoint_boundary,
        )

    def optimize(
        self,
        max_evaluations: int,
        batch_size: int = 1,
        *,
        execution_model: ExecutionModel = SYNC_BATCH_EXECUTION_MODEL,
        count_evaluation_cost: bool = True,
        initial_state: RunMethodStateT | None = None,
        stop_at_checkpoint_boundary: bool = False,
    ) -> tuple[RunResult[CandidateT], RunMethodStateT]:
        """Run the study and materialize the scalar best-result summary.

        Parameters
        ----------
        max_evaluations : int
            Evaluation budget for the run. With the default
            ``count_evaluation_cost=True``, this budget is charged against
            reported logical ``evaluation_count`` values, including inner
            kernel work and recorded evaluation failures. With
            ``count_evaluation_cost=False``, it counts attempt slots instead.
            In stale-async runs, submitted slots count even before they complete.
        batch_size : int, default=1
            Number of proposals to ask for per logical step.
        execution_model : ExecutionModel, default=SYNC_BATCH_EXECUTION_MODEL
            Execution-model contract that controls completion and assimilation
            order.
        count_evaluation_cost : bool, default=True
            Whether to consume budget using reported logical evaluation cost
            instead of attempt-slot count.
        initial_state : RunMethodStateT | None, optional
            Optional run-method state to start from.
        stop_at_checkpoint_boundary : bool, default=False
            Whether to return a checkpoint-safe terminal state boundary.

        Returns
        -------
        tuple[RunResult[CandidateT], RunMethodStateT]
            Terminal scalar run summary followed by the final run-method state.
        """
        if execution_model == STALE_ASYNC_EXECUTION_MODEL:
            run_report, state = self.run(
                max_evaluations=max_evaluations,
                batch_size=batch_size,
                execution_model=execution_model,
                count_evaluation_cost=count_evaluation_cost,
                initial_state=initial_state,
                stop_at_checkpoint_boundary=stop_at_checkpoint_boundary,
            )
            return (
                materialize_scalar_run_result(
                    run_report,
                    candidate_equal=self.problem.space.candidates_equal,
                ),
                state,
            )

        return optimize_study(
            self,
            max_evaluations=max_evaluations,
            batch_size=batch_size,
            execution_model=execution_model,
            count_evaluation_cost=count_evaluation_cost,
            initial_state=initial_state,
            stop_at_checkpoint_boundary=stop_at_checkpoint_boundary,
        )


install_frozen_generic_slots_pickle(Study)
