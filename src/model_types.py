# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright (c) 2026 Andrew Wyatt (Fewtarius)

"""
Single-file model type detection.

Both the model registry (for the label shown in /v1/models and the web UI)
and the PyTorch backend (to choose the diffusers pipeline class) need to know
whether a ``.safetensors`` checkpoint is SD 1.5, SDXL, FLUX or SD3.

Historically they used two different heuristics:

  - the registry matched substrings in the *filename* ("xl", "flux", "1-5")
  - the backend used the *file size* (>5.5 GB means SDXL)

Both are wrong for checkpoints whose name and size disagree with their
architecture.  A genuine SDXL checkpoint with no "xl" token in its filename
was labelled ``sd15``.

This module reads the ``.safetensors`` header - a small JSON prefix, no tensor
data - and classifies from the key names, which are authoritative.  It is
stdlib-only so the backend can import it without pulling in torch.
"""

import json
import logging
import struct
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# Guard against a corrupt header length sending us reading the whole file.
_MAX_HEADER_BYTES = 64 * 1024 * 1024


def read_safetensors_keys(path: Path) -> Optional[List[str]]:
    """Return the tensor key names in a ``.safetensors`` header.

    Reads only the 8-byte little-endian header length and the JSON header that
    follows it, never the tensor payload.

    Args:
        path: Path to a ``.safetensors`` file.

    Returns:
        List of key names, or None if the file cannot be read or parsed.
    """
    try:
        with open(path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return None
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len == 0 or header_len > _MAX_HEADER_BYTES:
                return None
            header = f.read(header_len)
            if len(header) != header_len:
                return None
            data = json.loads(header)
    except (OSError, ValueError) as exc:
        logger.debug("Could not read safetensors header from %s: %s", path, exc)
        return None

    if not isinstance(data, dict):
        return None
    return [key for key in data if key != "__metadata__"]


def classify_safetensors_keys(keys: Optional[List[str]]) -> Optional[str]:
    """Classify a single-file checkpoint from its tensor key names.

    Positively identifies SDXL, FLUX and SD3 (MMDiT) from their distinctive
    key families. Returns None when the keys do not positively match a known
    family, so callers can fall back to another heuristic rather than being
    forced into a wrong answer.

    Args:
        keys: Tensor key names from the safetensors header.

    Returns:
        "sdxl", "flux", "sd3", or None.
    """
    if not keys:
        return None

    def has_prefix(prefix: str) -> bool:
        return any(k.startswith(prefix) for k in keys)

    def contains(token: str) -> bool:
        return any(token in k for k in keys)

    # FLUX (MMDiT): double/single transformer blocks at the top level or under
    # the diffusion_model prefix.
    if has_prefix("double_blocks.") or has_prefix("single_blocks.") or contains(".double_blocks."):
        return "flux"

    # SD3 (MMDiT): joint attention blocks.
    if contains(".joint_blocks.") or has_prefix("joint_blocks."):
        return "sd3"

    # SDXL: a second text conditioner alongside the first. SD 1.5 ships only
    # conditioner.embedders.0.*; SDXL adds conditioner.embedders.1.* (open_clip).
    if has_prefix("conditioner.embedders.1."):
        return "sdxl"

    return None


def detect_single_file_type(path: Path) -> Optional[str]:
    """Detect the model family of a single-file ``.safetensors`` checkpoint.

    Args:
        path: Path to a ``.safetensors`` file.

    Returns:
        "sdxl", "flux", "sd3", or None when the type is inconclusive (wrong
        suffix, unreadable header, or unrecognised key family).
    """
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        return None
    return classify_safetensors_keys(read_safetensors_keys(path))


__all__ = [
    "read_safetensors_keys",
    "classify_safetensors_keys",
    "detect_single_file_type",
]
