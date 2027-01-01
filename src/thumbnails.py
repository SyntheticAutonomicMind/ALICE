# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright (c) 2026 Andrew Wyatt (Fewtarius)

"""
Thumbnail generation for the gallery.

The gallery grid used to load every full-resolution PNG, so a page of 100
images downloaded 100 full-size files. This module generates a small WebP
thumbnail next to each image and the gallery serves that instead, falling back
to the full image when no thumbnail exists.

Thumbnails are derived from the source filename (``abc123.png`` ->
``abc123.webp``) and stored beside the original, so no database field or
migration is needed: an image always has a predictable thumbnail path.

Pillow is imported lazily inside the functions so importing this module does
not require an image backend to be present.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Longest-edge size for thumbnails. The gallery tiles are far smaller; 512
# keeps them crisp on high-DPI displays without shipping full-resolution data.
THUMBNAIL_MAX_SIZE = 512

# WebP quality (1-100). 82 is visually transparent for photos at this size.
THUMBNAIL_QUALITY = 82

THUMBNAIL_SUFFIX = ".webp"


def thumbnail_path(image_path: Path) -> Path:
    """Return the thumbnail path for a full-resolution image path.

    ``/images/abc123.png`` -> ``/images/abc123.webp``.
    """
    return image_path.with_suffix(THUMBNAIL_SUFFIX)


def make_thumbnail(
    src: Path,
    dst: Optional[Path] = None,
    max_size: int = THUMBNAIL_MAX_SIZE,
    quality: int = THUMBNAIL_QUALITY,
) -> Optional[Path]:
    """Generate a WebP thumbnail for ``src``.

    Args:
        src: Path to the source image (any format Pillow can open).
        dst: Destination path. Defaults to ``thumbnail_path(src)``.
        max_size: Longest-edge size in pixels; aspect ratio is preserved.
        quality: WebP quality (1-100).

    Returns:
        The destination path on success, or None if the source could not be
        read or written. Failures are logged, not raised - a thumbnail is a
        nicety and must never break generation or serving.
    """
    if dst is None:
        dst = thumbnail_path(src)

    try:
        from PIL import Image

        with Image.open(src) as img:
            # Normalise modes WebP handles well and that would otherwise carry
            # an alpha channel we do not need for opaque SD output.
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            img.thumbnail((max_size, max_size))
            img.save(dst, "WEBP", quality=quality)
        return dst
    except Exception as exc:  # noqa: BLE001 - best-effort, never propagate
        logger.debug("Thumbnail generation failed for %s: %s", src, exc)
        return None


__all__ = [
    "THUMBNAIL_MAX_SIZE",
    "THUMBNAIL_QUALITY",
    "THUMBNAIL_SUFFIX",
    "thumbnail_path",
    "make_thumbnail",
]
