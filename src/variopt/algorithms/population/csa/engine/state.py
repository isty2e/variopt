"""Canonical CSA engine-state aggregates."""

from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from typing import Generic

from typing_extensions import Self

from variopt.generic_runtime import FrozenGenericSlotsCompat

from .....artifacts import Proposal
from .....json_types import (
    JSONDict,
    JSONValue,
    require_json_field,
    require_json_int,
    require_json_mapping,
    require_json_str,
)
from .....randomness import RandomStateSnapshot
from .....typevars import CandidateT
from ..banking.clustering.policy import CSAClusteringPolicy
from ..banking.growth.policy import CSABankGrowthPolicy
from ..generation.proposal.policy import CSAProposalPolicy
from ..generation.proposal.state.aggregate import CSAProposalState
from ..generation.proposal.state.attribution import PlannedProposalProvenance
from ..generation.state import GenerationRuntimeState
from ..progression.state import CSAProgressionState
from ..scoring.acceptance import CSAAcceptancePolicy
from ..scoring.model import CSAScoreModel
from ..selection.state import SeedSelectionState
from ..trace.events.state import CSAEventTraceState
from .banking_state import CSABankingState
from .scoring_state import CSAScoringState

_CSA_ENGINE_STATE_FORMAT = "variopt.csa_engine_state"
_CSA_ENGINE_STATE_VERSION = 2


@dataclass(frozen=True, slots=True)
class CSAPendingProposals(FrozenGenericSlotsCompat, Generic[CandidateT]):
    """Immutable registry of proposals currently outstanding in the engine.

    Parameters
    ----------
    proposals : tuple[Proposal[CandidateT], ...], default=()
        Outstanding proposals keyed by proposal id.
    """

    proposals: tuple[Proposal[CandidateT], ...] = ()
    _proposal_by_id: dict[str, Proposal[CandidateT]] = field(
        init=False,
        repr=False,
        compare=False,
        default_factory=dict,
    )

    def __post_init__(self) -> None:
        """Reject duplicate or unkeyed pending proposals."""
        proposal_by_id: dict[str, Proposal[CandidateT]] = {}
        for proposal in self.proposals:
            proposal_id = proposal.proposal_id
            if proposal_id is None:
                msg = "pending proposals must carry proposal ids"
                raise ValueError(msg)

            if proposal_id in proposal_by_id:
                msg = "pending proposals must have distinct proposal ids"
                raise ValueError(msg)

            proposal_by_id[proposal_id] = proposal

        object.__setattr__(self, "_proposal_by_id", proposal_by_id)

    @property
    def is_empty(self) -> bool:
        """Return whether the registry is empty."""
        return len(self.proposals) == 0

    def get(self, proposal_id: str) -> Proposal[CandidateT] | None:
        """Return the proposal matching one proposal id, if present.

        Parameters
        ----------
        proposal_id : str
            Proposal identifier to look up.

        Returns
        -------
        Proposal[CandidateT] | None
            Matching pending proposal, or ``None`` when no such proposal is
            registered.
        """
        return self._proposal_by_id.get(proposal_id)

    def add(self, proposal: Proposal[CandidateT]) -> Self:
        """Return a registry with one additional pending proposal.

        Parameters
        ----------
        proposal : Proposal[CandidateT]
            Proposal to register as pending.

        Returns
        -------
        Self
            Registry with ``proposal`` appended.

        Raises
        ------
        ValueError
            If ``proposal`` lacks a proposal id or duplicates an existing one.
        """
        proposal_id = proposal.proposal_id
        if proposal_id is None:
            msg = "pending proposals must carry proposal ids"
            raise ValueError(msg)

        if proposal_id in self._proposal_by_id:
            msg = "pending proposals must have distinct proposal ids"
            raise ValueError(msg)

        return type(self)(proposals=self.proposals + (proposal,))

    def remove_many(self, proposal_ids: AbstractSet[str]) -> Self:
        """Return a registry with the given proposal ids removed.

        Parameters
        ----------
        proposal_ids : collections.abc.Set[str]
            Proposal ids to remove.

        Returns
        -------
        Self
            Registry with all matching proposals removed.
        """
        if not proposal_ids:
            return self

        return type(self)(
            proposals=tuple(
                proposal
                for proposal in self.proposals
                if proposal.proposal_id not in proposal_ids
            ),
        )


@dataclass(frozen=True, slots=True)
class CSAEngineState(FrozenGenericSlotsCompat, Generic[CandidateT]):
    """Canonical internal state for the full CSA execution engine.

    Parameters
    ----------
    random_state : RandomStateSnapshot
        Canonical RNG snapshot for the engine.
    banking_state : CSABankingState[CandidateT]
        Bank and bank-adjacent runtime state.
    progression_state : CSAProgressionState
        Cutoff and run-boundary progression state.
    selection_state : SeedSelectionState
        Seed-selection runtime state.
    generation_state : GenerationRuntimeState[CandidateT]
        In-flight generation runtime state.
    proposal_state : CSAProposalState
        Proposal adaptation state.
    scoring_state : CSAScoringState[CandidateT]
        Score-model runtime state.
    pending_proposals : CSAPendingProposals[CandidateT]
        Outstanding proposals waiting for observations.
    trace_state : CSAEventTraceState[CandidateT] | None, default=None
        Optional diagnostic trace reducer state. This state is intentionally
        outside the durable checkpoint contract.
    proposal_index : int, default=0
        Monotone counter used for proposal id allocation.
    """

    random_state: RandomStateSnapshot
    banking_state: CSABankingState[CandidateT]
    progression_state: CSAProgressionState
    selection_state: SeedSelectionState
    generation_state: GenerationRuntimeState[CandidateT]
    proposal_state: CSAProposalState
    scoring_state: CSAScoringState[CandidateT]
    pending_proposals: CSAPendingProposals[CandidateT]
    trace_state: CSAEventTraceState[CandidateT] | None = None
    proposal_index: int = 0

    def __post_init__(self) -> None:
        """Reject invalid engine-state counters."""
        if self.proposal_index < 0:
            msg = "proposal_index must be non-negative"
            raise ValueError(msg)

    @property
    def checkpoint_blocker(self) -> str | None:
        """Return the first reason a checkpoint would lose in-flight work, if any."""
        if not self.pending_proposals.is_empty:
            return "CSA checkpoints require the pending proposal registry to be empty"
        if self.generation_state.is_active:
            return "CSA checkpoints require generation runtime to be idle"

        if (blocker := self.banking_state.checkpoint_blocker) is not None:
            return blocker
        return self.proposal_state.checkpoint_blocker

    def to_dict(
        self,
        *,
        candidate_to_dict: Callable[[CandidateT], JSONValue],
    ) -> JSONDict:
        """Return a JSON-safe checkpoint snapshot for a safe-boundary engine state.

        The snapshot contains only authoritative continuation state. Diagnostic
        trace reducer state is intentionally omitted.

        Parameters
        ----------
        candidate_to_dict : Callable[[CandidateT], JSONValue]
            Callback that converts canonical candidates into JSON-safe values.

        Returns
        -------
        JSONDict
            Versioned JSON-safe checkpoint snapshot without trace reducer state.

        Raises
        ------
        ValueError
            If the engine is not at a safe checkpoint boundary.
        """
        if (blocker := self.checkpoint_blocker) is not None:
            raise ValueError(blocker)

        return {
            "format": _CSA_ENGINE_STATE_FORMAT,
            "version": _CSA_ENGINE_STATE_VERSION,
            "random_state": self.random_state.to_dict(),
            "banking_state": self.banking_state.to_dict(
                candidate_to_dict=candidate_to_dict,
            ),
            "progression_state": self.progression_state.to_dict(),
            "selection_state": self.selection_state.to_dict(),
            "proposal_state": self.proposal_state.to_dict(),
            "scoring_state": self.scoring_state.to_dict(),
            "proposal_index": self.proposal_index,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, JSONValue],
        *,
        candidate_from_dict: Callable[[JSONValue], CandidateT],
        growth_policy: CSABankGrowthPolicy,
        clustering_policy: CSAClusteringPolicy,
        proposal_policy: CSAProposalPolicy,
        acceptance_policy: CSAAcceptancePolicy,
        score_model: CSAScoreModel[CandidateT],
    ) -> "CSAEngineState[CandidateT]":
        """Build a safe-boundary engine state from a JSON-safe checkpoint snapshot.

        Restored states start without diagnostic trace reducer state because
        trace reducers are not part of the durable checkpoint contract.

        Parameters
        ----------
        data : Mapping[str, JSONValue]
            Versioned JSON-safe checkpoint snapshot.
        candidate_from_dict : Callable[[JSONValue], CandidateT]
            Callback that reconstructs canonical candidates from JSON-safe
            values.
        growth_policy : CSABankGrowthPolicy
            Growth policy that owns the reconstructed banking state.
        clustering_policy : CSAClusteringPolicy
            Clustering policy that owns the reconstructed banking state.
        proposal_policy : CSAProposalPolicy
            Proposal policy that owns the reconstructed proposal state.
        acceptance_policy : CSAAcceptancePolicy
            Acceptance policy that owns the reconstructed scoring state.
        score_model : CSAScoreModel[CandidateT]
            Score model that owns the reconstructed scoring state.

        Returns
        -------
        CSAEngineState[CandidateT]
            Reconstructed safe-boundary engine state with ``trace_state=None``.

        Raises
        ------
        TypeError
            If the snapshot carries invalid field types.
        ValueError
            If the snapshot format or version is unsupported, or if the
            snapshot attempts to carry unsupported trace reducer state.
        """
        format_name = require_json_str(
            require_json_field(data, "format"),
            field_name="format",
        )
        version = require_json_int(
            require_json_field(data, "version"),
            field_name="version",
        )
        if format_name != _CSA_ENGINE_STATE_FORMAT:
            msg = "unsupported CSA checkpoint format"
            raise ValueError(msg)
        if version != _CSA_ENGINE_STATE_VERSION:
            msg = (
                "unsupported CSA checkpoint version: "
                f"expected {_CSA_ENGINE_STATE_VERSION}, received {version}"
            )
            raise ValueError(msg)
        if "trace_state" in data:
            msg = (
                "CSA checkpoints do not support trace_state; persist trace "
                "telemetry separately"
            )
            raise ValueError(msg)
        proposal_index = require_json_int(
            require_json_field(data, "proposal_index"),
            field_name="proposal_index",
        )
        random_state_data = require_json_mapping(
            require_json_field(data, "random_state"),
            field_name="random_state",
        )
        banking_state_data = require_json_mapping(
            require_json_field(data, "banking_state"),
            field_name="banking_state",
        )
        progression_state_data = require_json_mapping(
            require_json_field(data, "progression_state"),
            field_name="progression_state",
        )
        selection_state_data = require_json_mapping(
            require_json_field(data, "selection_state"),
            field_name="selection_state",
        )
        proposal_state_data = require_json_mapping(
            require_json_field(data, "proposal_state"),
            field_name="proposal_state",
        )
        scoring_state_data = require_json_mapping(
            require_json_field(data, "scoring_state"),
            field_name="scoring_state",
        )
        return cls(
            random_state=RandomStateSnapshot.from_dict(random_state_data),
            banking_state=CSABankingState[CandidateT].from_dict(
                banking_state_data,
                candidate_from_dict=candidate_from_dict,
                growth_policy=growth_policy,
                clustering_policy=clustering_policy,
            ),
            progression_state=CSAProgressionState.from_dict(progression_state_data),
            selection_state=SeedSelectionState.from_dict(selection_state_data),
            generation_state=GenerationRuntimeState[CandidateT](),
            proposal_state=CSAProposalState.from_dict(
                proposal_state_data,
                policy=proposal_policy,
            ),
            scoring_state=CSAScoringState[CandidateT].from_dict(
                scoring_state_data,
                acceptance_policy=acceptance_policy,
                score_model=score_model,
            ),
            pending_proposals=CSAPendingProposals[CandidateT](),
            trace_state=None,
            proposal_index=proposal_index,
        )

    def issue_sampled_proposal(
        self,
        candidate: CandidateT,
        *,
        random_state: RandomStateSnapshot,
    ) -> tuple[Proposal[CandidateT], Self]:
        """Issue an initial-bank or refresh sample with its advanced RNG snapshot.

        Parameters
        ----------
        candidate : CandidateT
            Sample already validated by the optimizer's search space.
        random_state : RandomStateSnapshot
            RNG snapshot after sampling this candidate.

        Returns
        -------
        tuple[Proposal[CandidateT], Self]
            Proposal and state with its ID allocated, pending entry registered,
            and RNG snapshot replaced. Generation tracking is unchanged.

        Raises
        ------
        ValueError
            If the next proposal ID is already pending.
        """
        proposal = Proposal(
            candidate=candidate, proposal_id=f"csa-{self.proposal_index}"
        )
        return proposal, replace(
            self,
            proposal_index=self.proposal_index + 1,
            pending_proposals=self.pending_proposals.add(proposal),
            random_state=random_state,
        )

    def replace_random_state(self, random_state: RandomStateSnapshot) -> Self:
        """Return a copy with one replacement RNG snapshot.

        Parameters
        ----------
        random_state : RandomStateSnapshot
            Replacement RNG snapshot.

        Returns
        -------
        Self
            Engine state with ``random_state`` replaced.
        """
        return replace(self, random_state=random_state)

    def issue_generation_proposal(
        self,
    ) -> tuple[Proposal[CandidateT], PlannedProposalProvenance | None, Self]:
        """Issue the next queued child without an intermediate untracked state.

        Returns
        -------
        tuple[Proposal[CandidateT], PlannedProposalProvenance | None, Self]
            Proposal, planned provenance, and state with the queue advanced,
            ID allocated, and both pending registries updated. The optimizer
            binds provenance after assembling the whole ask batch.

        Raises
        ------
        RuntimeError
            If the generation queue is empty.
        ValueError
            If the next proposal ID is already pending.
        """
        proposal_id = f"csa-{self.proposal_index}"
        generated, next_generation_state = self.generation_state.issue_next(proposal_id)
        proposal = Proposal(candidate=generated.candidate, proposal_id=proposal_id)

        return (
            proposal,
            generated.planned_attribution,
            replace(
                self,
                proposal_index=self.proposal_index + 1,
                pending_proposals=self.pending_proposals.add(proposal),
                generation_state=next_generation_state,
            ),
        )

    def consume_pending_proposals(self, proposal_ids: AbstractSet[str]) -> Self:
        """Return an engine state with some pending proposals removed.

        Parameters
        ----------
        proposal_ids : collections.abc.Set[str]
            Proposal ids to remove from the pending registry.

        Returns
        -------
        Self
            Engine state with the selected proposals removed.
        """
        return replace(
            self,
            pending_proposals=self.pending_proposals.remove_many(proposal_ids),
        )

    def consume_failed_pending_proposals(self, proposal_ids: AbstractSet[str]) -> Self:
        """Return an engine state after failed pending attempts are consumed.

        Parameters
        ----------
        proposal_ids : collections.abc.Set[str]
            Pending proposal identifiers whose evaluation attempts failed.

        Returns
        -------
        Self
            Engine state with failed proposal identifiers removed from the
            pending registry, generation runtime, and proposal-attribution
            queue without creating successful optimizer evidence.
        """
        if not proposal_ids:
            return self

        return replace(
            self,
            pending_proposals=self.pending_proposals.remove_many(proposal_ids),
            generation_state=self.generation_state.consume_failed_proposals(
                proposal_ids,
            ),
            proposal_state=self.proposal_state.remove_pending_attributions(
                proposal_ids,
            ),
        )
