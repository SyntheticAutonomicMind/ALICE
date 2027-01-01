# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright (c) 2026 Andrew Wyatt (Fewtarius)

"""
Tests for gallery thumbnail generation (src/thumbnails.py) and the
/images/{filename}/thumbnail endpoint.

Regression: the gallery grid loaded every full-resolution PNG, so a page of
images downloaded 100 full-size files. Thumbnails (small WebP) are now
generated at save time and served for the grid, with on-demand generation for
images that predate the feature.
"""

from pathlib import Path

import pytest

from src.thumbnails import (
    THUMBNAIL_MAX_SIZE,
    make_thumbnail,
    thumbnail_path,
)

# Pillow is a hard runtime dependency; these tests use a real tiny image.
Image = pytest.importorskip("PIL.Image", reason="Pillow required")


def _write_png(path: Path, size=(900, 700)):
    """Write a real PNG of the given size so thumbnailing has something to read."""
    img = Image.new("RGB", size, color=(123, 200, 40))
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# thumbnail_path
# ---------------------------------------------------------------------------

def test_thumbnail_path_swaps_suffix():
    assert thumbnail_path(Path("/images/abc123.png")) == Path("/images/abc123.webp")


def test_thumbnail_path_ignores_original_format():
    # A .jpg source still yields a .webp thumbnail.
    assert thumbnail_path(Path("/images/x.jpg")) == Path("/images/x.webp")


# ---------------------------------------------------------------------------
# make_thumbnail
# ---------------------------------------------------------------------------

def test_make_thumbnail_creates_webp(tmp_path):
    src = _write_png(tmp_path / "abc.png", size=(900, 700))
    out = make_thumbnail(src)
    assert out == tmp_path / "abc.webp"
    assert out.exists()
    with Image.open(out) as thumb:
        assert thumb.format == "WEBP"


def test_make_thumbnail_resizes_longest_edge(tmp_path):
    src = _write_png(tmp_path / "big.png", size=(2048, 1024))
    out = make_thumbnail(src)
    with Image.open(out) as thumb:
        w, h = thumb.size
    # Longest edge capped at THUMBNAIL_MAX_SIZE, aspect ratio preserved.
    assert max(w, h) == THUMBNAIL_MAX_SIZE
    assert w == 2 * h


def test_make_thumbnail_smaller_than_source(tmp_path):
    src = _write_png(tmp_path / "s.png", size=(1024, 1024))
    src_bytes = src.stat().st_size
    out = make_thumbnail(src)
    # WebP of a solid colour is tiny; just assert it is well under the source.
    assert out.stat().st_size < src_bytes


def test_make_thumbnail_missing_source_returns_none(tmp_path):
    assert make_thumbnail(tmp_path / "nope.png") is None


def test_make_thumbnail_custom_destination(tmp_path):
    src = _write_png(tmp_path / "d.png")
    dst = tmp_path / "custom_thumb.webp"
    out = make_thumbnail(src, dst=dst)
    assert out == dst
    assert dst.exists()


# ---------------------------------------------------------------------------
# /images/{filename}/thumbnail endpoint
# ---------------------------------------------------------------------------

def test_thumbnail_endpoint_generates_on_demand(tmp_path, monkeypatch):
    """A legacy image with no thumbnail gets one generated on first request."""
    from fastapi.testclient import TestClient
    from src import main

    # Set up a real image file with no thumbnail yet.
    img_path = _write_png(tmp_path / "legacy.png", size=(800, 600))
    thumb = thumbnail_path(img_path)
    assert not thumb.exists()

    # A gallery record pointing at that file.
    record = main.ImageRecord(
        id="legacy",
        filename="legacy.png",
        owner_api_key_id=None,
        is_public=True,
    )
    fake_gallery = type(
        "G",
        (),
        {"get_image": lambda self, image_id: record if image_id == "legacy" else None},
    )()

    monkeypatch.setattr(main, "gallery_manager", fake_gallery)
    monkeypatch.setattr(main.config.storage, "images_directory", tmp_path)

    client = TestClient(main.app)
    response = client.get("/images/legacy.png/thumbnail")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/webp"
    # The thumbnail was generated and cached on disk.
    assert thumb.exists()


def test_thumbnail_endpoint_404_for_unknown_image(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src import main

    fake_gallery = type("G", (), {"get_image": lambda self, image_id: None})()
    monkeypatch.setattr(main, "gallery_manager", fake_gallery)
    monkeypatch.setattr(main.config.storage, "images_directory", tmp_path)

    client = TestClient(main.app)
    response = client.get("/images/missing.png/thumbnail")
    assert response.status_code == 404


def test_thumbnail_endpoint_rejects_traversal(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src import main

    monkeypatch.setattr(main, "gallery_manager", object())
    client = TestClient(main.app)
    # A traversal-style name must never be served as an image. Depending on how
    # the client normalizes the encoded slash it is either rejected by the
    # handler guard (403) or never routed (404); neither is a 200.
    response = client.get("/images/..%2Fsecret.png/thumbnail")
    assert response.status_code in (403, 404)


@pytest.mark.asyncio
async def test_thumbnail_guard_rejects_embedded_slash(tmp_path, monkeypatch):
    """The handler's own guard rejects a filename with a path separator (403)."""
    from fastapi import HTTPException

    from src import main

    monkeypatch.setattr(main, "gallery_manager", object())
    with pytest.raises(HTTPException) as exc:
        await main.serve_image_thumbnail("a/b.png", current_user=None)
    assert exc.value.status_code == 403
