"""Private covariance-aware helpers for CSA proposal adaptation."""

from collections.abc import Sequence
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from ......spaces import LeafPath
from ......spaces.projections import HomogeneousNumericSubspaceDescriptor
from ......spaces.types import SpaceCandidateValue
from .state.aggregate import CSAProposalState
from .state.attribution import (
    NumericSubspaceAttribution,
    NumericSubspaceDisplacement,
)
from .state.stats import ProposalNumericSubspaceCovarianceStat

BoundaryT = TypeVar("BoundaryT")
StructuredCandidateT = TypeVar("StructuredCandidateT", bound=SpaceCandidateValue)
FloatVector = npt.NDArray[np.float64]
FloatMatrix = npt.NDArray[np.float64]


def build_numeric_subspace_attribution(
    *,
    descriptor: HomogeneousNumericSubspaceDescriptor[BoundaryT, StructuredCandidateT],
    source_candidate: StructuredCandidateT,
) -> NumericSubspaceAttribution:
    """Return immutable numeric-subspace attribution for one source candidate.

    Parameters
    ----------
    descriptor : HomogeneousNumericSubspaceDescriptor[BoundaryT, StructuredCandidateT]
        Numeric subspace descriptor used to project the candidate.
    source_candidate : StructuredCandidateT
        Candidate that seeds the attribution payload.

    Returns
    -------
    NumericSubspaceAttribution
        Immutable attribution payload storing the source coordinates.
    """
    return NumericSubspaceAttribution(
        leaf_paths=descriptor.leaf_paths,
        source_coordinates=descriptor.coordinates_from_candidate(source_candidate),
    )


def infer_numeric_subspace_displacement(
    *,
    descriptor: HomogeneousNumericSubspaceDescriptor[BoundaryT, StructuredCandidateT],
    attribution: NumericSubspaceAttribution,
    observed_candidate: StructuredCandidateT,
) -> NumericSubspaceDisplacement | None:
    """Return observed displacement from one attributed numeric source.

    Parameters
    ----------
    descriptor : HomogeneousNumericSubspaceDescriptor[BoundaryT, StructuredCandidateT]
        Numeric subspace descriptor used to project the observed candidate.
    attribution : NumericSubspaceAttribution
        Attribution payload created from the source candidate.
    observed_candidate : StructuredCandidateT
        Candidate observed after the attributed proposal step.

    Returns
    -------
    NumericSubspaceDisplacement | None
        Observed displacement when the descriptor matches the attribution leaf
        paths, otherwise ``None``.
    """
    if descriptor.leaf_paths != attribution.leaf_paths:
        return None

    observed_coordinates = descriptor.coordinates_from_candidate(observed_candidate)
    return NumericSubspaceDisplacement(
        leaf_paths=descriptor.leaf_paths,
        displacement_coordinates=tuple(
            observed_coordinate - source_coordinate
            for observed_coordinate, source_coordinate in zip(
                observed_coordinates,
                attribution.source_coordinates,
                strict=True,
            )
        ),
    )


def sample_covariance_guided_candidate(
    *,
    descriptor: HomogeneousNumericSubspaceDescriptor[BoundaryT, StructuredCandidateT],
    source_candidate: StructuredCandidateT,
    selected_paths: Sequence[LeafPath],
    proposal_state: CSAProposalState,
    max_coordinate_fraction: float,
    random_state: np.random.RandomState,
) -> tuple[StructuredCandidateT, tuple[LeafPath, ...]] | None:
    """Return one covariance-guided child when proposal state has enough signal.

    Parameters
    ----------
    descriptor : HomogeneousNumericSubspaceDescriptor[BoundaryT, StructuredCandidateT]
        Numeric subspace descriptor for the selected leaf family.
    source_candidate : StructuredCandidateT
        Candidate to perturb.
    selected_paths : Sequence[LeafPath]
        Editable leaf paths selected by the outer proposal logic.
    proposal_state : CSAProposalState
        Proposal-adaptation state carrying covariance estimates.
    max_coordinate_fraction : float
        Maximum fraction of the numeric range allowed per coordinate update.
    random_state : np.random.RandomState
        Random state used for covariance sampling.

    Returns
    -------
    tuple[StructuredCandidateT, tuple[LeafPath, ...]] | None
        Covariance-guided child and changed paths, or ``None`` when the state
        does not provide enough covariance signal.
    """
    policy = proposal_state.policy
    if policy.numeric_covariance_strength <= 0.0:
        return None

    covariance_stat = proposal_state.covariance_stat_for_leaf_paths(
        descriptor.leaf_paths,
    )
    if covariance_stat is None:
        return None

    if covariance_stat.observation_count < policy.numeric_covariance_min_observations:
        return None

    selected_path_set = {tuple(path) for path in selected_paths}
    if len(selected_path_set) == 0:
        return None

    sampled_delta = sample_covariance_delta(
        covariance_stat,
        proposal_state=proposal_state,
        random_state=random_state,
    )
    masked_delta = tuple(
        0.0 if path not in selected_path_set else sampled_delta[index]
        for index, path in enumerate(descriptor.leaf_paths)
    )
    clipped_delta = descriptor.clip_coordinate_deltas(
        tuple(policy.numeric_covariance_strength * delta for delta in masked_delta),
        max_coordinate_fraction=max_coordinate_fraction,
    )
    source_coordinates = descriptor.coordinates_from_candidate(source_candidate)
    candidate = descriptor.candidate_from_coordinates(
        source_candidate,
        tuple(
            source_coordinate + delta
            for source_coordinate, delta in zip(
                source_coordinates,
                clipped_delta,
                strict=True,
            )
        ),
    )
    changed_paths = descriptor.changed_leaf_paths(source_candidate, candidate)
    if len(changed_paths) == 0:
        return None
    return candidate, changed_paths


def sample_covariance_delta(
    covariance_stat: ProposalNumericSubspaceCovarianceStat,
    *,
    proposal_state: CSAProposalState,
    random_state: np.random.RandomState,
) -> tuple[float, ...]:
    """Return one correlated coordinate delta sampled from proposal covariance.

    Parameters
    ----------
    covariance_stat : ProposalNumericSubspaceCovarianceStat
        Covariance summary for one numeric leaf family.
    proposal_state : CSAProposalState
        Proposal-adaptation state carrying decay and ridge settings.
    random_state : np.random.RandomState
        Random state used for multivariate sampling.

    Returns
    -------
    tuple[float, ...]
        Sampled coordinate delta in descriptor order.

    Raises
    ------
    ValueError
        If the effective moments are non-finite or covariance stabilization
        exceeds the float64 range.
    numpy.linalg.LinAlgError
        If the covariance eigendecomposition does not converge.
    """
    covariance_mean: FloatVector = np.asarray(
        covariance_stat.effective_mean(
            current_update_index=proposal_state.update_index,
            adaptation_decay=proposal_state.policy.adaptation_decay,
        ),
        dtype=np.float64,
    )
    covariance_matrix: FloatMatrix = np.asarray(
        covariance_stat.effective_covariance(
            current_update_index=proposal_state.update_index,
            adaptation_decay=proposal_state.policy.adaptation_decay,
        ),
        dtype=np.float64,
    )
    if not (
        np.isfinite(covariance_mean).all() and np.isfinite(covariance_matrix).all()
    ):
        msg = "proposal covariance mean and covariance must be finite"
        raise ValueError(msg)

    try:
        with np.errstate(over="raise", invalid="raise"):
            symmetric_covariance = 0.5 * (covariance_matrix + covariance_matrix.T)
            eigenvalues, eigenvectors = np.linalg.eigh(symmetric_covariance)
            if not np.isfinite(eigenvalues).all():
                msg = "proposal covariance spectrum must be finite"
                raise ValueError(msg)
            stabilized_eigenvalues = (
                np.maximum(eigenvalues, 0.0)
                + proposal_state.policy.numeric_covariance_ridge
            )
    except FloatingPointError as error:
        msg = "proposal covariance arithmetic exceeds the float64 range"
        raise ValueError(msg) from error

    # Apply the spectral factor without reconstructing and refactoring the covariance.
    noise = random_state.standard_normal(size=covariance_stat.dimension)
    sampled_delta = covariance_mean + eigenvectors @ (
        np.sqrt(stabilized_eigenvalues) * noise
    )
    return tuple(float(value) for value in sampled_delta)
