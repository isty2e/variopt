"""Structural built-in nodes for CSA configuration manifests."""

from collections.abc import Mapping

from .....json_types import JSONDict, JSONValue

CSA_BUILTIN_COMPONENT_VERSION = 1


def builtin_component_node(
    *,
    identifier: str,
    configuration: Mapping[str, JSONValue],
    version: int = CSA_BUILTIN_COMPONENT_VERSION,
) -> JSONDict:
    """Return one structurally built-in manifest component node."""
    return {
        "kind": "builtin",
        "identifier": identifier,
        "version": version,
        "configuration": dict(configuration),
    }
