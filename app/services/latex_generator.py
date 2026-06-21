from __future__ import annotations

import re
from typing import Any


def generate_latex(regions_with_content: list[dict[str, Any]]) -> str:
    """Build a LaTeX document from ordered regions."""
    blocks: list[str] = []

    for region in regions_with_content:
        region_type = region.get("type", "")
        content = str(region.get("content", "")).strip()
        if not content:
            continue

        if region_type == "math":
            blocks.append(
                "\n".join(
                    [
                        "\\begin{equation}",
                        content,
                        "\\end{equation}",
                    ]
                )
            )
        else:
            text = re.sub(r"\s+", " ", content).strip().capitalize()
            text = text.replace("&", r"\&").replace("%", r"\%")
            escaped = _escape_text(text)
            blocks.append(escaped + "\n\\par")

    body = "\n\n".join(blocks).strip()

    return "\n".join(
        [
            "\\documentclass{article}",
            "\\usepackage{amsmath}",
            "\\begin{document}",
            body,
            "\\end{document}",
        ]
    )


def _escape_text(text: str) -> str:
    """Escape basic LaTeX special chars in plain text."""
    # &, % are escaped in the text branch before this call; omit \\ to avoid breaking \& \%.
    replacements = {
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text
