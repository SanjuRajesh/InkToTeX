from __future__ import annotations

from typing import Any


def sort_regions(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort regions in reading order (top-to-bottom, left-to-right)."""
    return sorted(regions, key=lambda region: (region["box"][1], region["box"][0]))
