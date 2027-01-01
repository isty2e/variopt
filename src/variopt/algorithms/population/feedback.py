"""Feedback projection for optimizers that own a search space."""

from typing import Generic, TypeVar

from typing_extensions import override

from ...artifacts import EvaluationAttemptBatch, Observation
from ...artifacts.alignment import revalidate_successes
from ...methods import RunMethod
from ...spaces import SearchSpace
from ...typevars import CandidateT, RunMethodStateT

BoundaryT = TypeVar("BoundaryT")


class PopulationRunMethod(
    RunMethod[RunMethodStateT, CandidateT, Observation[CandidateT]],
    Generic[RunMethodStateT, BoundaryT, CandidateT],
):
    """Project successful feedback under the receiving optimizer's equality."""

    space: SearchSpace[BoundaryT, CandidateT]

    @override
    def _feedback_records(
        self,
        attempts: EvaluationAttemptBatch[CandidateT, Observation[CandidateT]],
    ) -> tuple[Observation[CandidateT], ...]:
        # A producer may have considered the source and evaluated points equal.
        # Recheck before projection loses the distinction between them.
        checked = revalidate_successes(
            attempts, candidate_equal=self.space.candidates_equal
        )
        return super()._feedback_records(checked)
