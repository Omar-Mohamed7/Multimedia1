"""Compatibility checks for ColPali runtime dependencies."""
from __future__ import annotations

from importlib.metadata import version, PackageNotFoundError

from packaging.version import Version


def _get_version(pkg: str) -> Version:
    try:
        return Version(version(pkg))
    except PackageNotFoundError as e:
        raise RuntimeError(
            f"Missing dependency '{pkg}'. Run: python -m pip install -r requirements.txt"
        ) from e


def check_colpali_compatibility() -> None:
    """Validate dependency versions required by ColPali v1.2 loading path."""
    tf = _get_version("transformers")
    peft = _get_version("peft")

    # Known-good range for colpali-engine 0.3.4 + vidore/colpali-v1.2.
    if not (Version("4.46.1") <= tf < Version("4.47.0")):
        raise RuntimeError(
            f"Incompatible transformers version: {tf}. "
            "Expected >=4.46.1,<4.47.0. "
            "Run: python -m pip install -r requirements.txt"
        )

    if not (Version("0.11.0") <= peft < Version("0.12.0")):
        raise RuntimeError(
            f"Incompatible peft version: {peft}. "
            "Expected >=0.11.0,<0.12.0. "
            "Run: python -m pip install -r requirements.txt"
        )
