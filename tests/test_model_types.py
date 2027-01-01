# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright (c) 2026 Andrew Wyatt (Fewtarius)

"""
Tests for single-file model type detection (src/model_types.py).

The registry and the PyTorch backend both classify .safetensors checkpoints.
They previously used a filename heuristic and a file-size heuristic that
disagreed, so a real SDXL model with no "xl" token in its name was labelled
sd15. Detection now reads the safetensors header keys.
"""

import json
import struct
from pathlib import Path

import pytest

from src.model_types import (
    classify_safetensors_keys,
    detect_single_file_type,
    read_safetensors_keys,
)


def _write_safetensors(path: Path, keys):
    """Write a minimal .safetensors file: 8-byte header length + JSON header."""
    header = {k: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for k in keys}
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(b"\x00\x00")  # 2 bytes of fake tensor data


SD15_KEYS = [
    "cond_stage_model.transformer.text_model.embeddings.weight",
    "first_stage_model.encoder.down.0.block.0.norm1.weight",
    "model.diffusion_model.input_blocks.0.0.weight",
]

SDXL_KEYS = [
    "conditioner.embedders.0.transformer.text_model.embeddings.weight",
    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
    "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight",
]

FLUX_KEYS = [
    "double_blocks.0.img_attn.qkv.weight",
    "single_blocks.0.linear1.weight",
    "txt_in.weight",
]

SD3_KEYS = [
    "model.diffusion_model.joint_blocks.0.context_block.attn.qkv.weight",
    "model.diffusion_model.pos_embed.proj.weight",
]


# ---------------------------------------------------------------------------
# classify_safetensors_keys
# ---------------------------------------------------------------------------

def test_classify_sdxl_has_second_conditioner():
    assert classify_safetensors_keys(SDXL_KEYS) == "sdxl"


def test_classify_sd15_is_inconclusive_not_wrong():
    """SD 1.5 keys do not positively match a family; caller falls back."""
    assert classify_safetensors_keys(SD15_KEYS) is None


def test_classify_flux():
    assert classify_safetensors_keys(FLUX_KEYS) == "flux"


def test_classify_sd3():
    assert classify_safetensors_keys(SD3_KEYS) == "sd3"


def test_classify_empty_is_none():
    assert classify_safetensors_keys([]) is None
    assert classify_safetensors_keys(None) is None


# ---------------------------------------------------------------------------
# read_safetensors_keys
# ---------------------------------------------------------------------------

def test_read_keys_round_trip(tmp_path):
    p = tmp_path / "m.safetensors"
    _write_safetensors(p, SDXL_KEYS)
    keys = read_safetensors_keys(p)
    assert set(SDXL_KEYS).issubset(set(keys))
    assert "__metadata__" not in keys


def test_read_keys_missing_file(tmp_path):
    assert read_safetensors_keys(tmp_path / "nope.safetensors") is None


def test_read_keys_truncated(tmp_path):
    p = tmp_path / "bad.safetensors"
    p.write_bytes(b"\x01\x02")  # too short for an 8-byte length
    assert read_safetensors_keys(p) is None


# ---------------------------------------------------------------------------
# detect_single_file_type (end to end)
# ---------------------------------------------------------------------------

def test_detect_sdxl_from_file(tmp_path):
    p = tmp_path / "model.safetensors"
    _write_safetensors(p, SDXL_KEYS)
    assert detect_single_file_type(p) == "sdxl"


def test_detect_flux_from_file(tmp_path):
    p = tmp_path / "flux-dev.safetensors"
    _write_safetensors(p, FLUX_KEYS)
    assert detect_single_file_type(p) == "flux"


def test_detect_returns_none_for_non_safetensors(tmp_path):
    p = tmp_path / "model.bin"
    _write_safetensors(p, SDXL_KEYS)
    assert detect_single_file_type(p) is None


def test_detect_returns_none_for_directory(tmp_path):
    assert detect_single_file_type(tmp_path) is None
