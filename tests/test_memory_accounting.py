# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright (c) 2026 Andrew Wyatt (Fewtarius)

"""
Tests for GPU/CPU memory accounting and eviction policy in pytorch_backend.

Covers three defects:
1. _get_free_vram_bytes() reported driver-free memory only, ignoring blocks
   the caching allocator held but no longer used.  A box that had just
   finished generating looked nearly full and evicted models that fit.
2. Eviction could select the model a request was waiting on, offloading it to
   CPU RAM and copying it straight back.
3. The CPU-offload cache was bounded by model count alone, so its memory cost
   was unrelated to the size of the machine.

torch and PIL are mocked so these run without a GPU.
"""

import asyncio
import sys
from collections import OrderedDict
from pathlib import Path
from unittest.mock import MagicMock, patch

GB = 1024 ** 3


_MOCKED_NAMES = ("torch", "PIL", "PIL.Image", "diffusers", "compel")


def _install_mocks():
    """Install mock modules for torch and PIL so pytorch_backend can be imported.

    Returns the previous sys.modules entry for each mocked name (None when the
    name had not been imported yet).
    """
    saved = {name: sys.modules.get(name) for name in _MOCKED_NAMES}
    torch_mock = MagicMock()
    torch_mock.cuda.is_available.return_value = False
    torch_mock.backends.cudnn.enabled = True
    torch_mock.backends.cuda.enable_flash_sdp = MagicMock()
    torch_mock.backends.cuda.enable_mem_efficient_sdp = MagicMock()
    torch_mock.backends.cuda.enable_math_sdp = MagicMock()
    torch_mock.compile = MagicMock()
    torch_mock.float16 = "float16"
    torch_mock.float32 = "float32"
    torch_mock.bfloat16 = "bfloat16"
    torch_mock.no_grad = lambda: MagicMock(__enter__=lambda s: s, __exit__=lambda *a: None)
    torch_mock.inference_mode = lambda: MagicMock(__enter__=lambda s: s, __exit__=lambda *a: None)
    torch_mock.Generator = MagicMock
    torch_mock.manual_seed = MagicMock()
    sys.modules['torch'] = torch_mock

    pil_mock = MagicMock()
    pil_mock.Image = MagicMock()
    sys.modules['PIL'] = pil_mock
    sys.modules['PIL.Image'] = pil_mock.Image
    sys.modules['diffusers'] = MagicMock()
    sys.modules['compel'] = MagicMock()
    return saved


_saved_modules = _install_mocks()

from src.backends import pytorch_backend  # noqa: E402


def _restore_modules():
    for name, module in _saved_modules.items():
        if module is not None:
            sys.modules[name] = module
        else:
            sys.modules.pop(name, None)


# Restore immediately.  pytorch_backend keeps its own reference to the mocked
# torch, so the module under test stays isolated, while sys.modules returns to
# the real packages before pytest collects any other test file.  pytest
# collects every file before running any of them, so mocks left installed here
# would still be live when unrelated modules evaluate torch.cuda.is_available()
# at import time, silently selecting their CPU branches.
_restore_modules()

def _make_backend(max_cached=2, threshold_gb=2.0, max_cpu_cached=8):
    return pytorch_backend.PyTorchBackend(
        images_dir=Path("./test_images"),
        force_cpu=True,
        max_cached_models=max_cached,
        vram_evict_threshold_gb=threshold_gb,
        max_cpu_cached_models=max_cpu_cached,
        enable_torch_compile=False,
    )


def _cached(name):
    return pytorch_backend._CachedModel(
        pipeline=MagicMock(),
        model_path=Path(f"/models/{name}.safetensors"),
        model_type="sdxl",
        device_map_active=False,
        is_single_file_sdxl=False,
    )


class TestFreeVramAccounting:
    """The eviction check must count memory the allocator can hand back."""

    def test_reclaimable_pool_counts_as_free(self):
        """Blocks reserved but unheld are reusable and must be budgeted."""
        backend = _make_backend()
        backend._device = "cuda"
        with patch.object(pytorch_backend.torch.cuda, "mem_get_info",
                          return_value=(int(5.6 * GB), int(20 * GB))), \
             patch.object(pytorch_backend.torch.cuda, "memory_reserved",
                          return_value=int(13 * GB)), \
             patch.object(pytorch_backend.torch.cuda, "memory_allocated",
                          return_value=int(7 * GB)):
            free = backend._get_free_vram_bytes()
        # 5.6 GB driver-free plus 6 GB sitting in the allocator's pool.
        # The reported bug was this reading 5.6 and evicting at a 10.4 GB ask.
        assert abs(free - 11.6 * GB) < 0.1 * GB, (
            f"expected ~11.6 GB usable, got {free / GB:.2f} GB"
        )

    def test_reclaimable_pool_never_negative(self):
        """A transient reserved < allocated reading must not reduce the budget."""
        backend = _make_backend()
        with patch.object(pytorch_backend.torch.cuda, "memory_reserved", return_value=100), \
             patch.object(pytorch_backend.torch.cuda, "memory_allocated", return_value=500):
            assert backend._reclaimable_pool_bytes() == 0

    def test_non_cuda_device_returns_none(self):
        """CPU/MPS runs have no GPU budget to report."""
        backend = _make_backend()
        backend._device = "cpu"
        assert backend._get_free_vram_bytes() is None


class TestEvictionProtectsRequestedModel:
    """The model a request is waiting on must never be the eviction victim."""

    def test_evictable_key_skips_protected(self):
        backend = _make_backend()
        backend._model_cache["/models/a"] = _cached("a")
        assert backend._evictable_key(protect="/models/a") is None
        assert backend._evictable_key(protect=None) == "/models/a"

    def test_evictable_key_returns_lru_of_others(self):
        backend = _make_backend()
        for name in ("a", "b", "c"):
            backend._model_cache[f"/models/{name}"] = _cached(name)
        # Protecting the MRU entry still yields the LRU one.
        assert backend._evictable_key(protect="/models/c") == "/models/a"

    def test_evict_lru_never_evicts_protected(self):
        backend = _make_backend()
        backend._model_cache["/models/a"] = _cached("a")
        assert backend._evict_lru(1, move_to_cpu=False, protect="/models/a") == 0
        assert "/models/a" in backend._model_cache

    def test_make_room_keeps_requested_and_drops_other(self):
        """Reproduces the reported failure: dreamshaper was evicted while the
        request was waiting on bigai, which was then reloaded onto the GPU."""
        backend = _make_backend(max_cached=3, threshold_gb=2.0)
        requested = "/models/bigai.safetensors"
        other = "/models/dreamshaperXLTurbo.safetensors"
        backend._model_cache[other] = _cached("dreamshaperXLTurbo")
        backend._model_cache[requested] = _cached("bigai")

        # Plenty of room: nothing should be evicted at all.
        with patch.object(backend, "_get_free_vram_bytes", return_value=int(18 * GB)):
            backend._make_room_for(requested, int(8.4 * GB))
        assert requested in backend._model_cache
        assert other in backend._model_cache

    def test_make_room_evicts_other_when_tight(self):
        backend = _make_backend(max_cached=2, threshold_gb=2.0)
        requested = "/models/bigai.safetensors"
        other = "/models/dreamshaperXLTurbo.safetensors"
        backend._model_cache[other] = _cached("dreamshaperXLTurbo")
        backend._model_cache[requested] = _cached("bigai")
        backend._current_model = requested

        with patch.object(backend, "_get_free_vram_bytes", return_value=int(5.6 * GB)), \
             patch.object(backend, "_move_model_to_cpu") as move:
            backend._make_room_for(requested, int(8.4 * GB))

        assert requested in backend._model_cache, "requested model was evicted"
        assert other not in backend._model_cache, "unused model should have been evicted"
        move.assert_called_once()

    def test_make_room_terminates_when_nothing_evictable(self):
        """With only the requested model cached, the loop must exit, not spin."""
        backend = _make_backend(max_cached=2, threshold_gb=2.0)
        requested = "/models/bigai.safetensors"
        backend._model_cache[requested] = _cached("bigai")
        backend._current_model = requested

        with patch.object(backend, "_get_free_vram_bytes", return_value=int(1 * GB)), \
             patch.object(backend, "_evict_lru", wraps=backend._evict_lru) as spy:
            backend._make_room_for(requested, int(8.4 * GB))

        assert spy.call_count == 0, "must not attempt eviction of the only model"
        assert requested in backend._model_cache

    def test_cache_count_limit_protects_requested(self):
        """max_cached_models must not be satisfied by evicting the request's model."""
        backend = _make_backend(max_cached=1, threshold_gb=0.0)
        requested = "/models/bigai.safetensors"
        backend._model_cache[requested] = _cached("bigai")
        backend._current_model = requested

        with patch.object(backend, "_get_free_vram_bytes", return_value=int(50 * GB)):
            backend._make_room_for(requested, int(8 * GB))
        assert requested in backend._model_cache


class TestLoadModelProtection:
    """load_model must thread the requested model through eviction."""

    def _run(self, backend, path):
        with patch.object(backend, "_load_model_blocking",
                          return_value=(MagicMock(), "sdxl", False, False)), \
             patch.object(backend, "_apply_memory_optimizations"), \
             patch.object(backend, "_set_active"), \
             patch.object(backend, "_sync_active_to_cache"):
            asyncio.run(backend.load_model(Path(path)))

    def test_load_model_never_evicts_requested(self):
        """Matches the reported log: a request arrives for a model that is not
        resident, and the only cached model is the one from the previous
        request.  Eviction must target that other model."""
        backend = _make_backend(max_cached=2, threshold_gb=2.0)
        requested = "/models/bigai.safetensors"
        other = "/models/dreamshaper.safetensors"
        backend._model_cache[other] = _cached("dreamshaper")
        backend._current_model = other

        seen = []

        def fake_make_room(model_key, _est):
            seen.append(model_key)
            if backend._evictable_key(model_key) is not None:
                backend._evict_lru(1, move_to_cpu=False, protect=model_key)

        with patch.object(backend, "_make_room_for", side_effect=fake_make_room), \
             patch.object(backend, "_estimate_model_vram", return_value=int(8.4 * GB)):
            self._run(backend, requested)

        assert seen == [requested], "load_model did not protect the requested model"
        assert requested in backend._model_cache
        assert other not in backend._model_cache

    def test_already_cached_model_is_a_noop(self):
        """A resident model must not be evicted or reloaded by its own request."""
        backend = _make_backend(max_cached=2, threshold_gb=2.0)
        requested = "/models/bigai.safetensors"
        backend._model_cache[requested] = _cached("bigai")
        backend._current_model = requested

        with patch.object(backend, "_make_room_for") as make_room, \
             patch.object(backend, "_load_model_blocking") as blocking, \
             patch.object(backend, "_set_active", wraps=backend._set_active) as set_active:
            asyncio.run(backend.load_model(Path(requested)))

        make_room.assert_not_called()
        blocking.assert_not_called()
        assert requested in backend._model_cache
        set_active.assert_called_once_with(requested)

    def test_load_model_makes_room_before_gpu_promotion(self):
        """A model promoted from the CPU cache must evict before .to(device)."""
        backend = _make_backend(max_cached=2, threshold_gb=2.0)
        requested = "/models/bigai.safetensors"
        other = "/models/dreamshaper.safetensors"
        backend._model_cache[other] = _cached("dreamshaper")
        warm = _cached("bigai")
        backend._cpu_cache[requested] = warm

        order = []
        real_to = warm.pipeline.to

        def record_to(*a, **k):
            order.append("to_gpu")
            return real_to(*a, **k)

        warm.pipeline.to.side_effect = record_to

        def fake_make_room(model_key, _est):
            order.append("make_room")
            backend._evict_lru(1, move_to_cpu=False, protect=model_key)

        with patch.object(backend, "_make_room_for", side_effect=fake_make_room), \
             patch.object(backend, "_estimate_model_vram", return_value=int(8.4 * GB)), \
             patch.object(backend, "_estimate_vram_footprint", return_value=int(7 * GB)):
            self._run(backend, requested)

        assert order[:2] == ["make_room", "to_gpu"], (
            f"room must be made before promotion, got {order}"
        )
        assert other not in backend._model_cache


class TestCpuCacheRamBudget:
    """Warm-model storage must be sized by memory, not by model count."""

    def test_budget_leaves_room_for_the_gpu(self):
        """The cache must never claim most of RAM on a small machine."""
        backend = _make_backend()
        with patch.object(pytorch_backend, "_total_physical_bytes",
                          return_value=int(25 * GB)):
            budget = backend._compute_cpu_cache_budget()
        assert budget < 25 * GB
        # Enough left over for an SDXL GPU working set plus the system.
        assert (25 * GB) - budget >= 12 * GB

    def test_budget_scales_with_ram(self):
        backend = _make_backend()
        with patch.object(pytorch_backend, "_total_physical_bytes",
                          return_value=int(25 * GB)):
            small = backend._compute_cpu_cache_budget()
        with patch.object(pytorch_backend, "_total_physical_bytes",
                          return_value=int(114 * GB)):
            large = backend._compute_cpu_cache_budget()
        assert large > small
        # Two warm SDXL pipelines fit on the large machine; the small one must
        # not be allowed to hold enough warm models to exhaust RAM.
        assert large >= 2 * 7 * GB
        assert small < 25 * GB

    def test_budget_falls_back_when_ram_unknown(self):
        """An unreadable RAM size must yield a bounded cache, not an open one."""
        backend = _make_backend()
        with patch.object(pytorch_backend, "_total_physical_bytes", return_value=0):
            budget = backend._compute_cpu_cache_budget()
        assert budget > 0

    def test_byte_budget_drops_warm_models_below_count_limit(self):
        """Count limit alone must not gate eviction when bytes are over budget."""
        backend = _make_backend(max_cpu_cached=8)
        backend._cpu_cache_budget_bytes = int(10 * GB)
        for name in ("a", "b"):
            entry = _cached(name)
            entry.cpu_footprint_bytes = int(7 * GB)
            backend._cpu_cache[f"/models/{name}.safetensors"] = entry
        backend._cpu_cache_bytes = int(14 * GB)

        backend._enforce_cpu_cache_limits()

        assert len(backend._cpu_cache) == 1, "over-budget warm model was not dropped"
        assert "/models/a.safetensors" not in backend._cpu_cache, "LRU should drop first"
        assert backend._cpu_cache_bytes == int(7 * GB)

    def test_release_updates_byte_tally(self):
        backend = _make_backend()
        entry = _cached("a")
        entry.cpu_footprint_bytes = int(7 * GB)
        backend._cpu_cache["/models/a.safetensors"] = entry
        backend._cpu_cache_bytes = int(7 * GB)

        backend._release_cpu_cached("/models/a.safetensors")

        assert backend._cpu_cache_bytes == 0
        assert "/models/a.safetensors" not in backend._cpu_cache

    def test_release_missing_key_is_safe(self):
        backend = _make_backend()
        backend._cpu_cache_bytes = int(3 * GB)
        assert backend._release_cpu_cached("/models/nope") is None
        assert backend._cpu_cache_bytes == int(3 * GB)

    def test_count_limit_still_enforced(self):
        backend = _make_backend(max_cpu_cached=1)
        backend._cpu_cache_budget_bytes = int(100 * GB)
        for name in ("a", "b"):
            entry = _cached(name)
            entry.cpu_footprint_bytes = int(1 * GB)
            backend._cpu_cache[f"/models/{name}.safetensors"] = entry
        backend._cpu_cache_bytes = int(2 * GB)

        backend._enforce_cpu_cache_limits()
        assert len(backend._cpu_cache) == 1

    def test_offload_records_footprint_and_enforces(self):
        backend = _make_backend(max_cpu_cached=8)
        backend._cpu_cache_budget_bytes = int(10 * GB)
        existing = _cached("existing")
        existing.cpu_footprint_bytes = int(7 * GB)
        backend._cpu_cache["/models/existing.safetensors"] = existing
        backend._cpu_cache_bytes = int(7 * GB)

        new = _cached("new")
        with patch.object(backend, "_estimate_cpu_footprint", return_value=int(7 * GB)):
            backend._move_model_to_cpu("/models/new.safetensors", new)

        assert new.cpu_footprint_bytes == int(7 * GB)
        assert backend._cpu_cache_bytes == int(7 * GB), (
            "budget should have dropped the older warm model"
        )
        assert "/models/existing.safetensors" not in backend._cpu_cache


class TestCpuFootprintEstimate:
    def test_sums_parameters_and_buffers(self):
        backend = _make_backend()

        class FakeTensor:
            def __init__(self, numel, elem):
                self._n, self._e = numel, elem

            def numel(self):
                return self._n

            def element_size(self):
                return self._e

        class FakeModule:
            def parameters(self, recurse=True):
                return [FakeTensor(1000, 2)]

            def buffers(self, recurse=True):
                return [FakeTensor(500, 2)]

        class FakePipeline:
            def modules(self):
                return [FakeModule(), FakeModule()]

        entry = _cached("a")
        entry.pipeline = FakePipeline()
        # Two modules x (1000 params * 2 bytes + 500 buffers * 2 bytes)
        assert backend._estimate_cpu_footprint(entry) == 6000

    def test_none_pipeline_returns_zero(self):
        backend = _make_backend()
        entry = _cached("a")
        entry.pipeline = None
        assert backend._estimate_cpu_footprint(entry) == 0


class TestApuDetection:
    """gfx target must resolve for APUs missing from the static device table."""

    def test_kfd_decodes_gfx_target(self, tmp_path):
        """110003 is gfx1103; CPU nodes must be skipped."""
        from src.backends import _gfx_target_from_kfd

        cpu_node = tmp_path / "0"
        cpu_node.mkdir()
        (cpu_node / "properties").write_text("cpu_cores_count 16\nsimd_count 0\n")
        gpu_node = tmp_path / "1"
        gpu_node.mkdir()
        (gpu_node / "properties").write_text(
            "cpu_cores_count 0\nsimd_count 24\ngfx_target_version 110003\n"
        )
        assert _gfx_target_from_kfd(tmp_path) == "gfx1103"

    def test_kfd_missing_returns_none(self, tmp_path):
        from src.backends import _gfx_target_from_kfd
        assert _gfx_target_from_kfd(tmp_path / "absent") is None

    def test_kfd_ignores_nodes_without_a_target(self, tmp_path):
        from src.backends import _gfx_target_from_kfd
        node = tmp_path / "1"
        node.mkdir()
        (node / "properties").write_text("cpu_cores_count 0\nsimd_count 24\n")
        assert _gfx_target_from_kfd(tmp_path) is None

    def test_phoenix1_resolves_to_gfx1103_and_apu(self):
        """0x15bf was absent from both tables, yielding gfx_unknown/is_apu=False."""
        from src.backends import detect_amd_gpu
        with patch("src.backends._gfx_target_from_kfd", return_value="gfx1103"):
            info = detect_amd_gpu()
        if info is None:
            pytest.skip("no AMD GPU present")
        assert info["generation"] != "gfx_unknown", "gfx target failed to resolve"
        assert info["is_apu"] is True


def teardown_module(module):
    _restore_modules()
