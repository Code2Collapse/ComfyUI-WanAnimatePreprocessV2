# Copyright 2026 Code2Collapse - Apache License 2.0
"""Per-frame curve export (CSV / JSON / Nuke .chan) for the KANIBUS analysis nodes.

Shared by EARBlinkDetectorC2C, SaccadeClassifierC2C and WanGazeETHXGazeV2. Opt-in: with
``curve_export == "off"`` nothing is computed or written and the nodes return exactly what they
returned before. Files land in the ComfyUI output folder, named like the core save nodes
(``<prefix>_<counter:05>_.<ext>``); a prefix that escapes the output folder is refused by
``folder_paths.get_save_image_path``.

Nuke .chan is the plain-text channel file Camera / Axis nodes import: one line per frame,
``frame tx ty tz rx ry rz``. Frames with a missing value are left out so Nuke interpolates.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Sequence

CURVE_EXPORT_CHOICES = ["off", "csv", "json", "chan", "all"]
_EXTS = ("csv", "json", "chan")


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and v != v)


def _fmt(v) -> str:
    if _missing(v):
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        return repr(round(float(v), 6))
    s = str(v)
    if any(c in s for c in ',"\n\r'):
        s = '"' + s.replace('"', '""') + '"'
    return s


def _num_frames(columns: Dict[str, Sequence]) -> int:
    return max((len(c) for c in columns.values()), default=0)


def to_csv(columns: Dict[str, Sequence], frame_start: int = 1) -> str:
    names = list(columns)
    lines = [",".join(["frame"] + names)]
    for i in range(_num_frames(columns)):
        row = [str(frame_start + i)]
        for n in names:
            col = columns[n]
            row.append(_fmt(col[i] if i < len(col) else None))
        lines.append(",".join(row))
    return "\n".join(lines) + "\n"


def to_json(columns: Dict[str, Sequence], meta: Optional[dict] = None, frame_start: int = 1) -> str:
    n = _num_frames(columns)
    curves = {}
    for name, col in columns.items():
        curves[name] = [None if (i >= len(col) or _missing(col[i])) else col[i] for i in range(n)]
    return json.dumps({
        "meta": dict(meta or {}),
        "frame_start": int(frame_start),
        "frames": [frame_start + i for i in range(n)],
        "curves": curves,
    }, indent=1) + "\n"


def to_chan(rows: Sequence[Sequence], frame_start: int = 1) -> str:
    """rows[i] = (tx, ty, tz, rx, ry, rz); a row with any missing value is skipped."""
    out: List[str] = []
    for i, row in enumerate(rows):
        if len(row) != 6 or any(_missing(v) for v in row):
            continue
        out.append(" ".join([str(frame_start + i)] + ["%.6f" % float(v) for v in row]))
    return "\n".join(out) + ("\n" if out else "")


def deg(v):
    return None if _missing(v) else math.degrees(float(v))


def write_curve_files(fmt: str, prefix: str, payloads: Dict[str, str]) -> List[str]:
    """Write the selected payload(s) into the ComfyUI output folder; returns the absolute paths."""
    fmt = str(fmt or "off").lower()
    if fmt == "off":
        return []
    if fmt not in CURVE_EXPORT_CHOICES:
        raise ValueError("curve_export must be one of %s; got %r." % (CURVE_EXPORT_CHOICES, fmt))
    import folder_paths  # ComfyUI core; imported lazily so the helper stays testable

    prefix = (prefix or "").strip() or "c2c_curves/curve"
    out_dir = folder_paths.get_output_directory()
    try:
        folder, filename, counter, _sub, _pfx = folder_paths.get_save_image_path(prefix, out_dir)
    except Exception as exc:  # the core refuses a prefix outside the output folder
        raise ValueError(
            "curve_export_prefix %r is not inside the ComfyUI output folder (%s). Use a relative "
            "prefix such as 'c2c_curves/blink'." % (prefix, out_dir)) from exc
    os.makedirs(folder, exist_ok=True)
    exts = _EXTS if fmt == "all" else (fmt,)
    written: List[str] = []
    for ext in exts:
        path = os.path.join(folder, "%s_%05d_.%s" % (filename, counter, ext))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payloads[ext])
        written.append(os.path.abspath(path))
    return written


def export_result(fmt: str, prefix: str, result: tuple, build_payloads) -> object:
    """Return ``result`` unchanged when export is off; otherwise write the files and wrap the
    result with a UI text listing them. ``build_payloads()`` -> {"csv":..., "json":..., "chan":...}."""
    if str(fmt or "off").lower() == "off":
        return result
    paths = write_curve_files(fmt, prefix, build_payloads())
    return {"ui": {"text": ["\n".join(paths)]}, "result": result}


_PREFIX_TOOLTIP = (
    "File name prefix inside the ComfyUI output folder (a sub-folder is allowed, e.g. "
    "'c2c_curves/shot010'). A running counter is added so earlier exports are never overwritten. "
    "Only used when curve_export is not 'off'.")
