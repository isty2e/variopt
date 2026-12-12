"""Composite child-space adapters and replacement routing helpers."""

from collections.abc import Mapping, Sequence
from typing import Protocol, TypeAlias, TypeGuard, TypeVar

import numpy as np
from typing_extensions import Never

from ..permutation import PermutationSpace
from ..scalar import CategoricalSpace, IntegerSpace, RealSpace
from ..structured import LeafPath, StructuredLeafSpace
from ..types import SpaceBoundaryValue, SpaceCandidateValue, SpaceScalarValue
from .records import RecordCandidate

ElementInputT_contra = TypeVar("ElementInputT_contra", contravariant=True)
ElementCandidateT_contra = TypeVar(
    "ElementCandidateT_contra", bound=SpaceCandidateValue, contravariant=True
)


class _SequenceChild(Protocol[ElementInputT_contra, ElementCandidateT_contra]):
    """Sequence operations with child-specific inputs and structured outputs."""

    def normalize(
        self,
        raw_candidate: Sequence[ElementInputT_contra],
    ) -> tuple[SpaceCandidateValue, ...]:
        """Normalize one raw sequence-shaped child candidate.

        Parameters
        ----------
        raw_candidate : Sequence[ElementInputT_contra]
            Raw child candidate supplied through a composite boundary. Elements
            may still be boundary values instead of canonical candidate values.

        Returns
        -------
        tuple[SpaceCandidateValue, ...]
            Canonical child candidate for the sequence-shaped composite.
        """
        ...

    def validate(self, candidate: tuple[ElementCandidateT_contra, ...]) -> None:
        """Validate one canonical sequence-shaped child candidate.

        Parameters
        ----------
        candidate : tuple[ElementCandidateT_contra, ...]
            Canonical child candidate to validate.

        Raises
        ------
        TypeError
            If the candidate shape or element types do not match the child
            space contract.
        ValueError
            If the candidate values violate the child space domain.
        """
        ...

    def candidates_equal(
        self,
        left_candidate: tuple[ElementCandidateT_contra, ...],
        right_candidate: tuple[ElementCandidateT_contra, ...],
    ) -> bool:
        """Return whether two canonical sequence candidates denote one point."""
        ...

    def sample(
        self,
        random_state: np.random.RandomState,
    ) -> tuple[SpaceCandidateValue, ...]:
        """Sample one canonical sequence-shaped child candidate.

        Parameters
        ----------
        random_state : numpy.random.RandomState
            Random generator used for deterministic sampling.

        Returns
        -------
        tuple[SpaceCandidateValue, ...]
            Fresh canonical child candidate.
        """
        ...

    def leaf_paths(self) -> tuple[LeafPath, ...]:
        """Return all declared leaf paths for this composite child.

        Returns
        -------
        tuple[LeafPath, ...]
            Canonical leaf paths relative to this child space.
        """
        ...

    def leaf_space_at_path(self, path: LeafPath) -> StructuredLeafSpace:
        """Return the leaf space at one child path.

        Parameters
        ----------
        path : LeafPath
            Child-relative leaf path.

        Returns
        -------
        StructuredLeafSpace
            Leaf space declared at ``path``.
        """
        ...

    def leaf_value_at_path(
        self,
        candidate: tuple[ElementCandidateT_contra, ...],
        path: LeafPath,
    ) -> SpaceCandidateValue:
        """Return the leaf value stored at one path.

        Parameters
        ----------
        candidate : tuple[ElementCandidateT_contra, ...]
            Canonical child candidate to inspect.
        path : LeafPath
            Child-relative leaf path to read.

        Returns
        -------
        SpaceCandidateValue
            Canonical leaf value stored at ``path``.
        """
        ...

    def replace_leaf_values(
        self,
        candidate: tuple[ElementCandidateT_contra, ...],
        replacements: Mapping[LeafPath, SpaceCandidateValue],
    ) -> tuple[SpaceCandidateValue, ...]:
        """Return one candidate with leaf replacements applied.

        Parameters
        ----------
        candidate : tuple[ElementCandidateT_contra, ...]
            Canonical child candidate to update.
        replacements : Mapping[LeafPath, SpaceCandidateValue]
            Leaf-relative replacement mapping keyed by child-relative paths.

        Returns
        -------
        tuple[SpaceCandidateValue, ...]
            Updated canonical child candidate.
        """
        ...


class CompositeSequenceSpace(
    _SequenceChild[SpaceBoundaryValue, SpaceCandidateValue], Protocol
):
    """Sequence operations at the heterogeneous candidate boundary."""


class CompositeArraySpace(_SequenceChild[Never, Never], Protocol):
    """A homogeneous child whose element types are private to the array.

    A parent can sample the array and inspect its paths. It cannot supply
    arbitrary elements through this view; the array checks them at dispatch.
    """

    @property
    def element_space(self) -> StructuredLeafSpace:
        """Return the space shared by all array positions."""
        ...

    @property
    def length(self) -> int:
        """Return the fixed number of array positions."""
        ...


class CompositeRecordSpace(Protocol):
    """Protocol for record-shaped composite child spaces.

    Notes
    -----
    This protocol captures the record-oriented operations required by composite
    adapters when they route normalization, validation, sampling, and leaf
    replacement through heterogeneous child spaces.
    """

    @property
    def fields(self) -> tuple[tuple[str, "CompositeChildSpace"], ...]:
        """Return the declared record fields in canonical order.

        Returns
        -------
        tuple[tuple[str, CompositeChildSpace], ...]
            Field declarations as ``(name, child_space)`` pairs.
        """
        ...

    def normalize(
        self,
        raw_candidate: Mapping[str, SpaceBoundaryValue] | RecordCandidate,
    ) -> RecordCandidate:
        """Normalize one raw record-shaped child candidate.

        Parameters
        ----------
        raw_candidate : Mapping[str, SpaceBoundaryValue] | RecordCandidate
            Raw child candidate supplied through a composite boundary.

        Returns
        -------
        RecordCandidate
            Canonical record-shaped child candidate.
        """
        ...

    def validate(self, candidate: RecordCandidate) -> None:
        """Validate one canonical record-shaped child candidate.

        Parameters
        ----------
        candidate : RecordCandidate
            Canonical child candidate to validate.

        Raises
        ------
        TypeError
            If the candidate layout or field types are invalid.
        ValueError
            If any field value lies outside the declared child space.
        """
        ...

    def candidates_equal(
        self,
        left_candidate: RecordCandidate,
        right_candidate: RecordCandidate,
    ) -> bool:
        """Return whether two canonical record candidates denote one point."""
        ...

    def sample(self, random_state: np.random.RandomState) -> RecordCandidate:
        """Sample one canonical record-shaped child candidate.

        Parameters
        ----------
        random_state : numpy.random.RandomState
            Random generator used for deterministic sampling.

        Returns
        -------
        RecordCandidate
            Fresh canonical record-shaped child candidate.
        """
        ...

    def leaf_paths(self) -> tuple[LeafPath, ...]:
        """Return all declared leaf paths for this composite child.

        Returns
        -------
        tuple[LeafPath, ...]
            Canonical leaf paths relative to this child space.
        """
        ...

    def leaf_space_at_path(self, path: LeafPath) -> StructuredLeafSpace:
        """Return the leaf space at one child path.

        Parameters
        ----------
        path : LeafPath
            Child-relative leaf path.

        Returns
        -------
        StructuredLeafSpace
            Leaf space declared at ``path``.
        """
        ...

    def leaf_value_at_path(
        self,
        candidate: RecordCandidate,
        path: LeafPath,
    ) -> SpaceCandidateValue:
        """Return the leaf value stored at one path.

        Parameters
        ----------
        candidate : RecordCandidate
            Canonical child candidate to inspect.
        path : LeafPath
            Child-relative leaf path to read.

        Returns
        -------
        SpaceCandidateValue
            Canonical leaf value stored at ``path``.
        """
        ...

    def replace_leaf_values(
        self,
        candidate: RecordCandidate,
        replacements: Mapping[LeafPath, SpaceCandidateValue],
    ) -> RecordCandidate:
        """Return one candidate with leaf replacements applied.

        Parameters
        ----------
        candidate : RecordCandidate
            Canonical child candidate to update.
        replacements : Mapping[LeafPath, SpaceCandidateValue]
            Leaf-relative replacement mapping keyed by child-relative paths.

        Returns
        -------
        RecordCandidate
            Updated canonical child candidate.
        """
        ...


class ValidatedCompositeSequenceSpace(CompositeSequenceSpace, Protocol):
    """Sequence composite that can traverse a caller-validated candidate."""

    def leaf_value_at_validated_path(
        self,
        candidate: tuple[SpaceCandidateValue, ...],
        path: LeafPath,
    ) -> SpaceCandidateValue:
        """Return one child leaf without repeating full-candidate validation.

        Parameters
        ----------
        candidate : tuple[SpaceCandidateValue, ...]
            Canonical sequence candidate already validated by the current
            operation.
        path : LeafPath
            Child-relative leaf path to inspect.

        Returns
        -------
        SpaceCandidateValue
            Canonical leaf value stored at ``path``.
        """
        ...

    def replace_leaf_values_in_validated_candidate(
        self,
        candidate: tuple[SpaceCandidateValue, ...],
        replacements: Mapping[LeafPath, SpaceCandidateValue],
    ) -> tuple[SpaceCandidateValue, ...]:
        """Apply leaf replacements without repeating full-candidate validation.

        Parameters
        ----------
        candidate : tuple[SpaceCandidateValue, ...]
            Canonical sequence candidate already validated by the current
            operation.
        replacements : Mapping[LeafPath, SpaceCandidateValue]
            Leaf-relative replacement mapping.

        Returns
        -------
        tuple[SpaceCandidateValue, ...]
            Updated canonical child candidate.
        """
        ...


class ValidatedCompositeRecordSpace(CompositeRecordSpace, Protocol):
    """Record composite that can traverse a caller-validated candidate."""

    def leaf_value_at_validated_path(
        self,
        candidate: RecordCandidate,
        path: LeafPath,
    ) -> SpaceCandidateValue:
        """Return one child leaf without repeating full-candidate validation.

        Parameters
        ----------
        candidate : RecordCandidate
            Canonical record candidate already validated by the current
            operation.
        path : LeafPath
            Child-relative leaf path to inspect.

        Returns
        -------
        SpaceCandidateValue
            Canonical leaf value stored at ``path``.
        """
        ...

    def replace_leaf_values_in_validated_candidate(
        self,
        candidate: RecordCandidate,
        replacements: Mapping[LeafPath, SpaceCandidateValue],
    ) -> RecordCandidate:
        """Apply leaf replacements without repeating full-candidate validation.

        Parameters
        ----------
        candidate : RecordCandidate
            Canonical record candidate already validated by the current
            operation.
        replacements : Mapping[LeafPath, SpaceCandidateValue]
            Leaf-relative replacement mapping.

        Returns
        -------
        RecordCandidate
            Updated canonical child candidate.
        """
        ...


class CompositeCategoricalSpace(Protocol):
    """A categorical child whose choice type is private to the child.

    Parents can inspect choices and sample values without assuming that
    a string space, for example, accepts every scalar as input.
    """

    @property
    def choices(self) -> tuple[SpaceScalarValue, ...]:
        """Return the declared choices in sampling order."""
        ...

    def sample(self, random_state: np.random.RandomState) -> SpaceScalarValue:
        """Sample one of the declared choices.

        Parameters
        ----------
        random_state : numpy.random.RandomState
            Generator shared by the parent and its children.

        Returns
        -------
        SpaceScalarValue
            A choice in its declared scalar type.
        """
        ...

    def leaf_paths(self) -> tuple[LeafPath, ...]:
        """Return the root path that the parent prefixes with its field or index."""
        ...

    def leaf_space_at_path(self, path: LeafPath) -> StructuredLeafSpace:
        """Resolve a path after the parent removes its field or index.

        Parameters
        ----------
        path : LeafPath
            The empty path ``()`` for a categorical leaf.

        Returns
        -------
        StructuredLeafSpace
            The categorical child itself.

        Raises
        ------
        TypeError
            If the path descends below the leaf.
        """
        ...


CompositeLeafChildSpace: TypeAlias = (
    RealSpace | IntegerSpace | CompositeCategoricalSpace | PermutationSpace
)
CompositeNestedChildSpace: TypeAlias = (
    CompositeSequenceSpace | CompositeArraySpace | CompositeRecordSpace
)
CompositeChildSpace: TypeAlias = CompositeLeafChildSpace | CompositeNestedChildSpace


def _uses_categorical_dispatch(
    space: CompositeChildSpace,
) -> TypeGuard[CategoricalSpace[SpaceScalarValue]]:
    """Select the categorical calling convention inside the composite adapters.

    The adapter checks the scalar shape. The child matches the value against
    its own declared choices and enforces the canonical type.
    """
    return isinstance(space, CategoricalSpace)


def is_record_composite_space(
    space: CompositeChildSpace,
) -> TypeGuard[CompositeRecordSpace]:
    """Return whether one composite child space is record-shaped.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space to classify.

    Returns
    -------
    TypeGuard[CompositeRecordSpace]
        ``True`` when ``space`` exposes the record-shaped composite protocol.
    """
    return hasattr(space, "fields")


def _uses_sequence_dispatch(
    space: CompositeChildSpace,
) -> TypeGuard[CompositeSequenceSpace]:
    """Select the sequence calling convention inside the composite adapters.

    The adapter checks the outer container. The child checks length and
    elements, unless the parent already validated the candidate for traversal.
    """
    return hasattr(space, "child_spaces") or hasattr(space, "element_space")


def require_record_composite_space(space: CompositeChildSpace) -> CompositeRecordSpace:
    """Return one record-shaped composite child space or raise.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space to validate.

    Returns
    -------
    CompositeRecordSpace
        Record-shaped composite child space.

    Raises
    ------
    TypeError
        If ``space`` is not record-shaped.
    """
    if not is_record_composite_space(space):
        msg = "expected a record-shaped composite child space"
        raise TypeError(msg)
    return space


def is_validated_record_composite_space(
    space: CompositeRecordSpace,
) -> TypeGuard[ValidatedCompositeRecordSpace]:
    """Return whether a record composite exposes validated traversal hooks.

    Parameters
    ----------
    space : CompositeRecordSpace
        Record-shaped composite child space.

    Returns
    -------
    TypeGuard[ValidatedCompositeRecordSpace]
        ``True`` when ``space`` can reuse caller-side candidate validation for
        leaf traversal and replacement.
    """
    return hasattr(space, "leaf_value_at_validated_path") and hasattr(
        space,
        "replace_leaf_values_in_validated_candidate",
    )


def is_validated_sequence_composite_space(
    space: CompositeSequenceSpace,
) -> TypeGuard[ValidatedCompositeSequenceSpace]:
    """Return whether a sequence composite exposes validated traversal hooks.

    Parameters
    ----------
    space : CompositeSequenceSpace
        Sequence-shaped composite child space.

    Returns
    -------
    TypeGuard[ValidatedCompositeSequenceSpace]
        ``True`` when ``space`` can reuse caller-side candidate validation for
        leaf traversal and replacement.
    """
    return hasattr(space, "leaf_value_at_validated_path") and hasattr(
        space,
        "replace_leaf_values_in_validated_candidate",
    )


def require_real_boundary_value(value: SpaceBoundaryValue) -> float | int:
    """Return one real-space boundary value or raise.

    Parameters
    ----------
    value : SpaceBoundaryValue
        Raw boundary value to validate.

    Returns
    -------
    float | int
        Numeric boundary value accepted by :class:`RealSpace`.

    Raises
    ------
    TypeError
        If ``value`` is not numeric or is a boolean.
    """
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        msg = "real child candidate must be numeric"
        raise TypeError(msg)
    return value


def require_integer_boundary_value(value: SpaceBoundaryValue) -> int:
    """Return one integer-space boundary value or raise.

    Parameters
    ----------
    value : SpaceBoundaryValue
        Raw boundary value to validate.

    Returns
    -------
    int
        Canonical integer boundary value.

    Raises
    ------
    TypeError
        If ``value`` is not a canonical integer.
    """
    if type(value) is not int:
        msg = "integer child candidate must be a canonical integer"
        raise TypeError(msg)
    return value


def require_scalar_boundary_value(value: SpaceBoundaryValue) -> SpaceScalarValue:
    """Return one scalar categorical value or raise.

    Parameters
    ----------
    value : SpaceBoundaryValue
        Raw boundary value to validate.

    Returns
    -------
    SpaceScalarValue
        Scalar categorical value suitable for
        :class:`CategoricalSpace` normalization.

    Raises
    ------
    TypeError
        If ``value`` is not one of the supported scalar types.
    """
    if isinstance(value, (bool, int, float, str, bytes, bytearray)):
        return value

    msg = "categorical child candidate must be scalar"
    raise TypeError(msg)


def require_permutation_boundary_value(value: SpaceBoundaryValue) -> Sequence[int]:
    """Return one permutation-space boundary value or raise.

    Parameters
    ----------
    value : SpaceBoundaryValue
        Raw boundary value to validate.

    Returns
    -------
    Sequence[int]
        Integer sequence suitable for permutation normalization.

    Raises
    ------
    TypeError
        If ``value`` is not a non-string integer sequence.
    """
    if isinstance(value, (bytes, bytearray, str)) or not isinstance(value, Sequence):
        msg = "permutation child candidate must be a non-string sequence"
        raise TypeError(msg)

    normalized_elements: list[int] = []
    for element in value:
        if type(element) is not int:
            msg = "permutation child candidate must contain only canonical integers"
            raise TypeError(msg)
        normalized_elements.append(element)
    return tuple(normalized_elements)


def require_record_boundary_value(
    value: SpaceBoundaryValue,
) -> Mapping[str, SpaceBoundaryValue] | RecordCandidate:
    """Return one record-composite boundary value or raise.

    Parameters
    ----------
    value : SpaceBoundaryValue
        Raw boundary value to validate.

    Returns
    -------
    Mapping[str, SpaceBoundaryValue] | RecordCandidate
        Record-shaped boundary payload accepted by a record child space.

    Raises
    ------
    TypeError
        If ``value`` is neither a mapping nor a :class:`RecordCandidate`.
    """
    if isinstance(value, RecordCandidate):
        return value

    if not isinstance(value, Mapping):
        msg = "record child candidate must be a mapping or RecordCandidate"
        raise TypeError(msg)
    return value


def require_sequence_boundary_value(
    value: SpaceBoundaryValue,
) -> Sequence[SpaceBoundaryValue]:
    """Return one sequence-composite boundary value or raise.

    Parameters
    ----------
    value : SpaceBoundaryValue
        Raw boundary value to validate.

    Returns
    -------
    Sequence[SpaceBoundaryValue]
        Sequence-shaped boundary payload accepted by a sequence child space.

    Raises
    ------
    TypeError
        If ``value`` is not a non-string sequence.
    """
    if isinstance(value, (bytes, bytearray, str)) or not isinstance(value, Sequence):
        msg = "sequence child candidate must be a non-string sequence"
        raise TypeError(msg)
    return value


def require_real_candidate(value: SpaceCandidateValue) -> float:
    """Return one canonical real child candidate or raise.

    Parameters
    ----------
    value : SpaceCandidateValue
        Canonical candidate value to validate.

    Returns
    -------
    float
        Canonical floating-point candidate value.

    Raises
    ------
    TypeError
        If ``value`` is not a canonical float.
    """
    if type(value) is not float:
        msg = "real child candidate must be a canonical float"
        raise TypeError(msg)
    return value


def require_integer_candidate(value: SpaceCandidateValue) -> int:
    """Return one canonical integer child candidate or raise.

    Parameters
    ----------
    value : SpaceCandidateValue
        Canonical candidate value to validate.

    Returns
    -------
    int
        Canonical integer candidate value.

    Raises
    ------
    TypeError
        If ``value`` is not a canonical integer.
    """
    if type(value) is not int:
        msg = "integer child candidate must be a canonical integer"
        raise TypeError(msg)
    return value


def require_scalar_candidate(value: SpaceCandidateValue) -> SpaceScalarValue:
    """Return one canonical scalar categorical candidate or raise.

    Parameters
    ----------
    value : SpaceCandidateValue
        Canonical candidate value to validate.

    Returns
    -------
    SpaceScalarValue
        Scalar categorical candidate value.

    Raises
    ------
    TypeError
        If ``value`` is not one of the supported scalar types.
    """
    if isinstance(value, (bool, int, float, str, bytes, bytearray)):
        return value

    msg = "categorical child candidate must be scalar"
    raise TypeError(msg)


def require_permutation_candidate(value: SpaceCandidateValue) -> tuple[int, ...]:
    """Return one canonical permutation child candidate or raise.

    Parameters
    ----------
    value : SpaceCandidateValue
        Canonical candidate value to validate.

    Returns
    -------
    tuple[int, ...]
        Canonical permutation candidate.

    Raises
    ------
    TypeError
        If ``value`` is not a tuple of canonical integers.
    """
    if not isinstance(value, tuple):
        msg = "permutation child candidate must be a canonical tuple"
        raise TypeError(msg)

    normalized_elements: list[int] = []
    for element in value:
        if type(element) is not int:
            msg = "permutation child candidate must contain only canonical integers"
            raise TypeError(msg)
        normalized_elements.append(element)
    return tuple(normalized_elements)


def require_sequence_candidate(
    value: SpaceCandidateValue,
) -> tuple[SpaceCandidateValue, ...]:
    """Return one canonical sequence-composite child candidate or raise.

    Parameters
    ----------
    value : SpaceCandidateValue
        Canonical candidate value to validate.

    Returns
    -------
    tuple[SpaceCandidateValue, ...]
        Canonical sequence-shaped child candidate.

    Raises
    ------
    TypeError
        If ``value`` is not a canonical tuple.
    """
    if not isinstance(value, tuple):
        msg = "sequence child candidate must be a canonical tuple"
        raise TypeError(msg)
    return value


def require_record_candidate(value: SpaceCandidateValue) -> RecordCandidate:
    """Return one canonical record-composite child candidate or raise.

    Parameters
    ----------
    value : SpaceCandidateValue
        Canonical candidate value to validate.

    Returns
    -------
    RecordCandidate
        Canonical record-shaped child candidate.

    Raises
    ------
    TypeError
        If ``value`` is not a :class:`RecordCandidate`.
    """
    if not isinstance(value, RecordCandidate):
        msg = "record child candidate must be a canonical RecordCandidate"
        raise TypeError(msg)
    return value


def group_child_replacements(
    replacements: Mapping[LeafPath, SpaceCandidateValue],
) -> dict[int | str, dict[LeafPath, SpaceCandidateValue]]:
    """Group non-empty replacement paths by their first child segment.

    Parameters
    ----------
    replacements : Mapping[LeafPath, SpaceCandidateValue]
        Flat mapping of replacement paths relative to a composite child space.

    Returns
    -------
    dict[int | str, dict[LeafPath, SpaceCandidateValue]]
        Nested mapping keyed by the first path segment, with the remainder of
        each path stored relative to that child.

    Raises
    ------
    TypeError
        If a replacement path does not identify a child segment.
    """
    grouped: dict[int | str, dict[LeafPath, SpaceCandidateValue]] = {}
    for path, replacement in replacements.items():
        if len(path) == 0:
            msg = "composite replacement paths must include at least one segment"
            raise TypeError(msg)
        head = path[0]
        tail = path[1:]
        if head not in grouped:
            grouped[head] = {}
        grouped[head][tail] = replacement
    return grouped


def normalize_child_space(
    space: CompositeChildSpace,
    raw_candidate: SpaceBoundaryValue,
) -> SpaceCandidateValue:
    """Normalize one heterogeneous child candidate.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space responsible for normalization.
    raw_candidate : SpaceBoundaryValue
        Raw boundary candidate supplied for that child space.

    Returns
    -------
    SpaceCandidateValue
        Canonical child candidate produced by ``space``.

    Raises
    ------
    TypeError
        If ``raw_candidate`` cannot be coerced into the boundary contract of
        ``space``.
    """
    if isinstance(space, RealSpace):
        return space.normalize(require_real_boundary_value(raw_candidate))

    if isinstance(space, IntegerSpace):
        return space.normalize(require_integer_boundary_value(raw_candidate))

    if _uses_categorical_dispatch(space):
        return space.normalize(require_scalar_boundary_value(raw_candidate))

    if isinstance(space, PermutationSpace):
        return space.normalize(require_permutation_boundary_value(raw_candidate))

    if is_record_composite_space(space):
        return require_record_composite_space(space).normalize(
            require_record_boundary_value(raw_candidate),
        )

    if _uses_sequence_dispatch(space):
        return space.normalize(require_sequence_boundary_value(raw_candidate))

    msg = "unsupported composite child space"
    raise TypeError(msg)


def validate_child_space(
    space: CompositeChildSpace,
    candidate: SpaceCandidateValue,
) -> None:
    """Validate one heterogeneous canonical child candidate.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space responsible for validation.
    candidate : SpaceCandidateValue
        Canonical child candidate to validate.

    Raises
    ------
    TypeError
        If ``candidate`` does not match the canonical value shape required by
        ``space``.
    ValueError
        If ``candidate`` violates the child space domain.
    """
    if isinstance(space, RealSpace):
        space.validate(require_real_candidate(candidate))
        return

    if isinstance(space, IntegerSpace):
        space.validate(require_integer_candidate(candidate))
        return

    if _uses_categorical_dispatch(space):
        space.validate(require_scalar_candidate(candidate))
        return

    if isinstance(space, PermutationSpace):
        space.validate(require_permutation_candidate(candidate))
        return

    if is_record_composite_space(space):
        require_record_composite_space(space).validate(
            require_record_candidate(candidate),
        )
        return

    if _uses_sequence_dispatch(space):
        space.validate(require_sequence_candidate(candidate))
        return

    msg = "unsupported composite child space"
    raise TypeError(msg)


def child_candidates_equal(
    space: CompositeChildSpace,
    left_candidate: SpaceCandidateValue,
    right_candidate: SpaceCandidateValue,
) -> bool:
    """Return candidate equality through a heterogeneous child-space seam.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space responsible for candidate identity semantics.
    left_candidate : SpaceCandidateValue
        Left canonical child candidate.
    right_candidate : SpaceCandidateValue
        Right canonical child candidate.

    Returns
    -------
    bool
        Whether the child candidates denote the same child-space point.

    Raises
    ------
    TypeError
        If either candidate does not match the child-space canonical shape.
    ValueError
        If either candidate violates the child-space domain.
    """
    if isinstance(space, RealSpace):
        return space.candidates_equal(
            require_real_candidate(left_candidate),
            require_real_candidate(right_candidate),
        )

    if isinstance(space, IntegerSpace):
        return space.candidates_equal(
            require_integer_candidate(left_candidate),
            require_integer_candidate(right_candidate),
        )

    if _uses_categorical_dispatch(space):
        return space.candidates_equal(
            require_scalar_candidate(left_candidate),
            require_scalar_candidate(right_candidate),
        )

    if isinstance(space, PermutationSpace):
        return space.candidates_equal(
            require_permutation_candidate(left_candidate),
            require_permutation_candidate(right_candidate),
        )

    if is_record_composite_space(space):
        return require_record_composite_space(space).candidates_equal(
            require_record_candidate(left_candidate),
            require_record_candidate(right_candidate),
        )

    if _uses_sequence_dispatch(space):
        return space.candidates_equal(
            require_sequence_candidate(left_candidate),
            require_sequence_candidate(right_candidate),
        )

    msg = "unsupported composite child space"
    raise TypeError(msg)


def sample_child_space(
    space: CompositeChildSpace,
    random_state: np.random.RandomState,
) -> SpaceCandidateValue:
    """Sample one heterogeneous canonical child candidate.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space to sample from.
    random_state : numpy.random.RandomState
        Random generator used for deterministic sampling.

    Returns
    -------
    SpaceCandidateValue
        Fresh canonical child candidate from ``space``.
    """
    if isinstance(space, RealSpace):
        return space.sample(random_state)

    if isinstance(space, IntegerSpace):
        return space.sample(random_state)

    if _uses_categorical_dispatch(space):
        return space.sample(random_state)

    if isinstance(space, PermutationSpace):
        return space.sample(random_state)

    if is_record_composite_space(space):
        return require_record_composite_space(space).sample(random_state)

    if _uses_sequence_dispatch(space):
        return space.sample(random_state)

    msg = "unsupported composite child space"
    raise TypeError(msg)


def leaf_value_at_child_space(
    space: CompositeChildSpace,
    candidate: SpaceCandidateValue,
    path: LeafPath,
) -> SpaceCandidateValue:
    """Return one leaf value through a heterogeneous child-space seam.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space that owns the leaf path.
    candidate : SpaceCandidateValue
        Canonical child candidate to inspect.
    path : LeafPath
        Leaf path relative to ``space``.

    Returns
    -------
    SpaceCandidateValue
        Canonical leaf value stored at ``path``.

    Raises
    ------
    TypeError
        If ``candidate`` is not valid for ``space``.
    """
    if isinstance(space, RealSpace):
        return space.leaf_value_at_path(require_real_candidate(candidate), path)

    if isinstance(space, IntegerSpace):
        return space.leaf_value_at_path(require_integer_candidate(candidate), path)

    if _uses_categorical_dispatch(space):
        return space.leaf_value_at_path(
            require_scalar_candidate(candidate),
            path,
        )

    if isinstance(space, PermutationSpace):
        return space.leaf_value_at_path(require_permutation_candidate(candidate), path)

    if is_record_composite_space(space):
        return require_record_composite_space(space).leaf_value_at_path(
            require_record_candidate(candidate),
            path,
        )

    if _uses_sequence_dispatch(space):
        return space.leaf_value_at_path(require_sequence_candidate(candidate), path)

    msg = "unsupported composite child space"
    raise TypeError(msg)


def leaf_value_at_validated_child_space(
    space: CompositeChildSpace,
    candidate: SpaceCandidateValue,
    path: LeafPath,
) -> SpaceCandidateValue:
    """Return one child leaf for a candidate validated by the caller.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space that owns the leaf path.
    candidate : SpaceCandidateValue
        Canonical child candidate already validated as part of the parent
        candidate.
    path : LeafPath
        Leaf path relative to ``space``.

    Returns
    -------
    SpaceCandidateValue
        Canonical leaf value stored at ``path``.

    Notes
    -----
    Built-in child spaces use their validated traversal hooks. Custom composite
    child spaces without those hooks fall back to the public method so their own
    validation and topology contracts remain authoritative.
    """
    if isinstance(space, RealSpace):
        return space.leaf_value_at_validated_path(
            require_real_candidate(candidate), path
        )

    if isinstance(space, IntegerSpace):
        return space.leaf_value_at_validated_path(
            require_integer_candidate(candidate),
            path,
        )

    if _uses_categorical_dispatch(space):
        return space.leaf_value_at_validated_path(
            require_scalar_candidate(candidate),
            path,
        )

    if isinstance(space, PermutationSpace):
        return space.leaf_value_at_validated_path(
            require_permutation_candidate(candidate),
            path,
        )

    if is_record_composite_space(space):
        record_space = require_record_composite_space(space)
        record_candidate = require_record_candidate(candidate)
        if is_validated_record_composite_space(record_space):
            return record_space.leaf_value_at_validated_path(
                record_candidate,
                path,
            )
        return record_space.leaf_value_at_path(record_candidate, path)

    if _uses_sequence_dispatch(space):
        sequence_candidate = require_sequence_candidate(candidate)
        if is_validated_sequence_composite_space(space):
            return space.leaf_value_at_validated_path(sequence_candidate, path)
        return space.leaf_value_at_path(sequence_candidate, path)

    msg = "unsupported composite child space"
    raise TypeError(msg)


def replace_leaf_values_in_child_space(
    space: CompositeChildSpace,
    candidate: SpaceCandidateValue,
    replacements: Mapping[LeafPath, SpaceCandidateValue],
) -> SpaceCandidateValue:
    """Apply leaf replacements through a heterogeneous child-space seam.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space that owns the candidate.
    candidate : SpaceCandidateValue
        Canonical child candidate to update.
    replacements : Mapping[LeafPath, SpaceCandidateValue]
        Leaf-relative replacement mapping.

    Returns
    -------
    SpaceCandidateValue
        Updated canonical child candidate.

    Raises
    ------
    TypeError
        If ``candidate`` is not valid for ``space`` or if replacement values do
        not match the leaf contract.
    """
    if isinstance(space, RealSpace):
        return space.replace_leaf_values(
            require_real_candidate(candidate), replacements
        )

    if isinstance(space, IntegerSpace):
        return space.replace_leaf_values(
            require_integer_candidate(candidate), replacements
        )

    if _uses_categorical_dispatch(space):
        return space.replace_leaf_values(
            require_scalar_candidate(candidate),
            replacements,
        )

    if isinstance(space, PermutationSpace):
        return space.replace_leaf_values(
            require_permutation_candidate(candidate),
            replacements,
        )

    if is_record_composite_space(space):
        return require_record_composite_space(space).replace_leaf_values(
            require_record_candidate(candidate),
            replacements,
        )

    if _uses_sequence_dispatch(space):
        return space.replace_leaf_values(
            require_sequence_candidate(candidate),
            replacements,
        )

    msg = "unsupported composite child space"
    raise TypeError(msg)


def replace_leaf_values_in_validated_child_space(
    space: CompositeChildSpace,
    candidate: SpaceCandidateValue,
    replacements: Mapping[LeafPath, SpaceCandidateValue],
) -> SpaceCandidateValue:
    """Apply child leaf replacements after parent-side candidate validation.

    Parameters
    ----------
    space : CompositeChildSpace
        Child space that owns the candidate.
    candidate : SpaceCandidateValue
        Canonical child candidate already validated as part of the parent
        candidate.
    replacements : Mapping[LeafPath, SpaceCandidateValue]
        Leaf-relative replacement mapping.

    Returns
    -------
    SpaceCandidateValue
        Updated canonical child candidate.

    Notes
    -----
    Replacement values still flow through their owning leaf-space contracts.
    Only full validation of unchanged child structure is skipped for built-in
    spaces that expose validated traversal hooks.
    """
    if isinstance(space, RealSpace):
        return space.replace_leaf_values_in_validated_candidate(
            require_real_candidate(candidate),
            replacements,
        )

    if isinstance(space, IntegerSpace):
        return space.replace_leaf_values_in_validated_candidate(
            require_integer_candidate(candidate),
            replacements,
        )

    if _uses_categorical_dispatch(space):
        return space.replace_leaf_values_in_validated_candidate(
            require_scalar_candidate(candidate),
            replacements,
        )

    if isinstance(space, PermutationSpace):
        return space.replace_leaf_values_in_validated_candidate(
            require_permutation_candidate(candidate),
            replacements,
        )

    if is_record_composite_space(space):
        record_space = require_record_composite_space(space)
        record_candidate = require_record_candidate(candidate)
        if is_validated_record_composite_space(record_space):
            return record_space.replace_leaf_values_in_validated_candidate(
                record_candidate,
                replacements,
            )
        return record_space.replace_leaf_values(record_candidate, replacements)

    if _uses_sequence_dispatch(space):
        sequence_candidate = require_sequence_candidate(candidate)
        if is_validated_sequence_composite_space(space):
            return space.replace_leaf_values_in_validated_candidate(
                sequence_candidate,
                replacements,
            )
        return space.replace_leaf_values(sequence_candidate, replacements)

    msg = "unsupported composite child space"
    raise TypeError(msg)
