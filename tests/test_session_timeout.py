# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2025 The ALICE Authors

"""Session timeout and live config validation tests.

Covers the class of defect where a configured value is read once into a
module-level constant and then never again, so the admin panel and the running
service disagree about the setting in force.
"""

import re
import time
from pathlib import Path

import pytest

from src import auth
from src.config import ConfigUpdateError, get_load_problems, load_config, validate_setting


@pytest.fixture
def restore_timeout():
    """Restore the module-level timeout after a test changes it."""
    original = auth.get_session_timeout()
    yield
    auth.set_session_timeout(original)


# ---------------------------------------------------------------------------
# Runtime timeout
# ---------------------------------------------------------------------------

def test_set_session_timeout_is_visible_to_getters(restore_timeout):
    auth.set_session_timeout(86400)
    assert auth.get_session_timeout() == 86400
    assert auth.get_inactivity_timeout() == 86400


def test_low_timeout_is_ignored(restore_timeout):
    auth.set_session_timeout(3600)
    auth.set_session_timeout(0)
    assert auth.get_session_timeout() == 3600


def test_session_created_before_change_honors_new_timeout(restore_timeout):
    """Raising the timeout must rescue sessions that already exist."""
    auth.set_session_timeout(900)
    session = auth.Session(id="s1", token="t1")
    session.last_accessed = time.time() - 3600
    assert session.is_expired()

    auth.set_session_timeout(86400)
    assert not session.is_expired()


def test_lowering_timeout_expires_existing_session(restore_timeout):
    auth.set_session_timeout(86400)
    session = auth.Session(id="s2", token="t2")
    session.last_accessed = time.time() - 3600
    assert not session.is_expired()

    auth.set_session_timeout(900)
    assert session.is_expired()


def test_refresh_extends_deadline_under_current_timeout(restore_timeout):
    auth.set_session_timeout(86400)
    session = auth.Session(id="s3", token="t3")
    session.refresh()
    assert session.time_remaining() == pytest.approx(86400, abs=5)
    assert session.expires_at == pytest.approx(session.last_accessed + 86400)


def test_explicit_duration_is_fixed(restore_timeout, tmp_path):
    """A session created with an explicit duration ignores config changes."""
    auth.set_session_timeout(86400)
    manager = auth.AuthManager(tmp_path)
    session = manager.create_session(duration_seconds=120)
    assert session.effective_timeout() == 120

    auth.set_session_timeout(900)
    session.last_accessed = time.time() - 200
    assert session.is_expired()


def test_manager_session_follows_config_change(restore_timeout, tmp_path):
    auth.set_session_timeout(900)
    manager = auth.AuthManager(tmp_path)
    session = manager.create_session()

    auth.set_session_timeout(86400)
    session.last_accessed = time.time() - 7200
    assert not session.is_expired()
    assert manager.get_session(session.id) is session


def test_manager_drops_expired_session(restore_timeout, tmp_path):
    auth.set_session_timeout(900)
    manager = auth.AuthManager(tmp_path)
    session = manager.create_session()

    session.last_accessed = time.time() - 1000
    assert manager.get_session(session.id) is None


def test_list_sessions_reports_live_deadline(restore_timeout, tmp_path):
    """The admin session list must show the expiry actually in force."""
    auth.set_session_timeout(900)
    manager = auth.AuthManager(tmp_path)
    session = manager.create_session()

    auth.set_session_timeout(86400)
    listed = {s.id: s for s in manager.list_sessions()}
    assert listed[session.id].expires_at == pytest.approx(session.last_accessed + 86400)


def test_session_roundtrips_through_storage(restore_timeout, tmp_path):
    """Persisted sessions must reload with their timeout intact."""
    auth.set_session_timeout(900)
    manager = auth.AuthManager(tmp_path)
    fixed = manager.create_session(duration_seconds=120)
    manager.create_session()

    reloaded = auth.AuthManager(tmp_path)
    assert reloaded.get_session(fixed.id).effective_timeout() == 120


# ---------------------------------------------------------------------------
# Config value validation
# ---------------------------------------------------------------------------

def test_validate_setting_coerces_string_int():
    assert validate_setting("server", "session_timeout_seconds", "86400") == 86400


def test_validate_setting_rejects_out_of_range():
    with pytest.raises(ConfigUpdateError):
        validate_setting("server", "session_timeout_seconds", 0)


def test_validate_setting_rejects_unknown_key():
    with pytest.raises(ConfigUpdateError):
        validate_setting("server", "registrationMode", "open")


def test_validate_setting_rejects_unknown_section():
    with pytest.raises(ConfigUpdateError):
        validate_setting("nonsense", "port", 1)


def test_validate_setting_maps_blank_to_none():
    assert validate_setting("models", "default_model", "") is None


def test_validate_setting_handles_unconstrained_field():
    assert validate_setting("storage", "retention_days", "30") == 30
    assert validate_setting("logging", "level", "INFO") == "INFO"


def test_validate_setting_coerces_bool():
    assert validate_setting("generation", "force_cpu", "true") is True
    assert validate_setting("generation", "force_cpu", "false") is False
    assert validate_setting("generation", "force_cpu", False) is False


def test_validate_setting_coerces_path():
    value = validate_setting("storage", "images_directory", "/tmp/images")
    assert isinstance(value, Path)
    assert str(value) == "/tmp/images"


# ---------------------------------------------------------------------------
# Loader resilience
# ---------------------------------------------------------------------------

def test_bad_value_keeps_rest_of_section(tmp_path):
    """One invalid value must not discard the rest of the file."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  api_key: secret\n"
        "  session_timeout_seconds: 5\n"
        "generation:\n"
        "  default_steps: not-a-number\n"
        "  default_guidance_scale: 9.0\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.server.host == "127.0.0.1"
    assert config.server.api_key == "secret"
    assert config.server.session_timeout_seconds == 900
    assert config.generation.default_steps == 25
    assert config.generation.default_guidance_scale == 9.0

    problems = get_load_problems()
    assert any("server.session_timeout_seconds" in p for p in problems)
    assert any("generation.default_steps" in p for p in problems)


def test_unknown_section_is_reported(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("server:\n  port: 8080\nobsolete:\n  thing: 1\n", encoding="utf-8")

    config = load_config(config_file)

    assert config.server.port == 8080
    assert any("obsolete" in p for p in get_load_problems())


def test_unreadable_section_falls_back_to_defaults(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("server: [1, 2, 3]\n", encoding="utf-8")

    config = load_config(config_file)

    assert config.server.port == 8080
    assert any("not a mapping" in p for p in get_load_problems())


# ---------------------------------------------------------------------------
# Admin UI drift guard
# ---------------------------------------------------------------------------

def test_admin_form_keys_map_to_config_fields():
    """Every key the admin panel posts must exist in the config models.

    A form key with no matching field is silently written to the YAML file and
    ignored at runtime, which is how a setting appears to save while doing
    nothing.
    """
    from src.config import _SECTION_MODELS

    web_dir = Path(__file__).resolve().parent.parent / "web"
    unknown = []
    for html_file in web_dir.glob("*.html"):
        for key in re.findall(r'data-key="([^"]+)"', html_file.read_text(encoding="utf-8")):
            section, _, setting = key.partition(".")
            model = _SECTION_MODELS.get(section)
            if model is None or setting not in model.model_fields:
                unknown.append(key)

    assert not unknown, f"admin UI posts keys with no config field: {sorted(set(unknown))}"


# ---------------------------------------------------------------------------
# Admin settings endpoint
# ---------------------------------------------------------------------------

@pytest.fixture
def admin_client(tmp_path, monkeypatch):
    """TestClient with admin auth bypassed and ALICE_CONFIG pointed at a temp file."""
    from fastapi.testclient import TestClient
    from src import main

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "server:\n  port: 8080\n  session_timeout_seconds: 900\n", encoding="utf-8"
    )
    monkeypatch.setenv("ALICE_CONFIG", str(config_file))

    # The admin endpoints edit the file the loader recorded at import time.
    from src import config as config_module

    monkeypatch.setattr(config_module, "_CONFIG_PATH", config_file)

    saved_timeout = main.config.server.session_timeout_seconds
    main.app.dependency_overrides[main.verify_admin_key] = lambda: True
    try:
        yield TestClient(main.app), config_file
    finally:
        main.app.dependency_overrides.pop(main.verify_admin_key, None)
        main.config.server.session_timeout_seconds = saved_timeout
        auth.set_session_timeout(saved_timeout)


def test_put_rejects_invalid_value_without_writing(admin_client):
    client, config_file = admin_client
    before = config_file.read_text(encoding="utf-8")

    response = client.put("/v1/admin/config", json={"server.session_timeout_seconds": 5})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, str)
    assert "session_timeout_seconds" in detail
    assert "nothing was saved" in detail
    assert config_file.read_text(encoding="utf-8") == before


def test_put_rejects_unknown_key(admin_client):
    client, _ = admin_client
    response = client.put("/v1/admin/config", json={"server.sessionTimeOut": 86400})
    assert response.status_code == 422
    assert "unknown setting" in response.json()["detail"]


def test_put_applies_timeout_live(admin_client):
    client, config_file = admin_client
    response = client.put("/v1/admin/config", json={"server.session_timeout_seconds": 86400})

    assert response.status_code == 200
    assert auth.get_session_timeout() == 86400
    assert "session_timeout_seconds: 86400" in config_file.read_text(encoding="utf-8")


def test_get_reports_timeout_in_force(admin_client):
    """The panel must show the timeout the service is using, not the file copy."""
    client, _ = admin_client
    auth.set_session_timeout(86400)

    response = client.get("/v1/admin/config")

    assert response.status_code == 200
    assert response.json()["server"]["session_timeout_seconds"] == 86400


def test_documented_settings_are_writable(admin_client):
    """Every key in the API docstring must survive validation."""
    client, _ = admin_client
    response = client.put(
        "/v1/admin/config",
        json={
            "server.require_auth": True,
            "generation.default_steps": 30,
            "models.civitai_api_key": "your-key-here",
        },
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["changes"]) == 3


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def test_setup_logging_applies_level_to_running_logger():
    """A live level change must reach the root logger and its handlers."""
    import logging as logging_module

    from src.config import LoggingConfig, setup_logging

    root = logging_module.getLogger()
    saved_level = root.level
    saved_handler_levels = [h.level for h in root.handlers]
    try:
        setup_logging(LoggingConfig(level="ERROR"))
        assert root.level == logging_module.ERROR
        assert all(h.level == logging_module.ERROR for h in root.handlers)
    finally:
        root.setLevel(saved_level)
        for handler, level in zip(root.handlers, saved_handler_levels):
            handler.setLevel(level)


def test_live_badges_name_only_settings_applied_at_runtime():
    """Every [Live] badge must describe a value the running service re-reads.

    The list below is the audited set: each entry is read per request (or
    applied by the settings handler) rather than captured at construction.
    Adding a [Live] badge without wiring the setting up fails here.
    """
    import pathlib
    import re

    html = pathlib.Path(__file__).parent.parent.joinpath("web", "admin.html").read_text(encoding="utf-8")

    control_keys = {}
    for match in re.finditer(r'<(?:input|select)[^>]*id="([^"]+)"[^>]*data-key="([^"]+)"', html):
        control_keys[match.group(1)] = match.group(2)
    for match in re.finditer(r'<(?:input|select)[^>]*data-key="([^"]+)"[^>]*id="([^"]+)"', html):
        control_keys[match.group(2)] = match.group(1)

    live_ids = re.findall(r'<label for="([^"]+)"[^>]*>[^<]*<span[^>]*>\[Live\]</span>', html)
    live_keys = {control_keys[control_id] for control_id in live_ids}

    expected = {
        "audio.default_cfg_scale",
        "audio.default_model",
        "audio.default_seconds",
        "audio.default_steps",
        "audio.enabled",
        "audio.request_timeout_seconds",
        "audio.unload_after_generate",
        "generation.cancel_on_disconnect",
        "generation.default_guidance_scale",
        "generation.default_height",
        "generation.default_scheduler",
        "generation.default_steps",
        "generation.default_width",
        "generation.request_timeout",
        "server.block_nsfw",
        "server.session_timeout_seconds",
    }
    assert live_keys == expected


def test_admin_config_reports_only_real_fields_with_model_defaults(admin_client):
    """An empty config file must round-trip to the model defaults.

    Guards against the panel inventing keys, dropping keys, or hardcoding a
    fallback that drifts from the loader (generation.default_scheduler used to
    report 'ddim' while the model defaulted to 'dpm++_sde_karras').

    server.session_timeout_seconds is the one exception: the endpoint reports
    the timeout in force rather than the file copy, so it is compared against
    auth.get_session_timeout() instead of the model default.
    """
    import pathlib

    from src import main

    client, config_file = admin_client
    config_file.write_text("", encoding="utf-8")

    data = client.get("/v1/admin/config").json()
    assert set(data) == {"server", "models", "generation", "storage", "logging", "audio", "model_cache"}

    def normalize(value):
        if isinstance(value, pathlib.Path):
            return str(value)
        if value == "":
            return None
        return value

    for section, reported in data.items():
        model_fields = type(getattr(main.config, section)).model_fields
        unknown = set(reported) - set(model_fields)
        assert not unknown, f"{section} reports fields that do not exist: {sorted(unknown)}"

        for name, value in reported.items():
            if (section, name) == ("server", "session_timeout_seconds"):
                # Reported as the timeout in force, not the file copy, so it
                # can differ from the model default when an earlier config load
                # set the process global.
                assert value == auth.get_session_timeout(), (
                    f"server.session_timeout_seconds reported {value!r}, "
                    f"in force is {auth.get_session_timeout()!r}"
                )
                continue

            default = model_fields[name].get_default(call_default_factory=True)
            assert normalize(value) == normalize(default), (
                f"{section}.{name} reported {value!r}, model default is {default!r}"
            )


def test_config_path_follows_the_loader_not_a_search_order(tmp_path, monkeypatch):
    """The admin endpoints must edit the file the loader read.

    They used to run their own search (env, ~/.config/alice, /etc/alice,
    ./config.yaml) while the loader used only ALICE_CONFIG or ./config.yaml,
    so saves could land in a file the service never reads.
    """
    from src import config as config_module

    home = tmp_path / "home"
    (home / ".config" / "alice").mkdir(parents=True)
    (home / ".config" / "alice" / "config.yaml").write_text("server:\n  port: 1111\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("ALICE_CONFIG", raising=False)

    loaded = tmp_path / "repo.yaml"
    loaded.write_text("server:\n  port: 2222\n", encoding="utf-8")

    saved = config_module._CONFIG_PATH
    try:
        config_module.load_config(str(loaded))
        assert config_module.get_config_path() == loaded
    finally:
        config_module._CONFIG_PATH = saved


# ---------------------------------------------------------------------------
# Generation defaults reach the live backend on save
# ---------------------------------------------------------------------------

def test_put_generation_defaults_reaches_backend(admin_client, monkeypatch):
    """A saved generation default must propagate to the running generator.

    Regression: PUT /v1/admin/config updated config.generation in memory, but
    the backend held a constructor snapshot, so the next generation used the
    old value until restart.
    """
    from src import main

    fake_backend = type("B", (), {"default_steps": 25})()
    fake_generator = type(
        "G",
        (),
        {
            "_backend": fake_backend,
            "_routing_backends": {},
            "update_generation_defaults": (
                lambda self, **kw: [
                    setattr(b, k, v)
                    for b in [self._backend]
                    for k, v in kw.items()
                ]
            ),
        },
    )()
    monkeypatch.setattr(main, "generator", fake_generator)

    response = client_put(admin_client, {"generation.default_steps": 42})

    assert response.status_code == 200
    assert fake_backend.default_steps == 42


def test_put_model_keys_reach_download_manager(admin_client, monkeypatch):
    """A saved CivitAI key must reach the download manager, not just config."""
    from src import main

    fake_dm = type("DM", (), {"civitai_api_key": "old"})()
    monkeypatch.setattr(main, "download_manager", fake_dm)
    monkeypatch.setattr(main, "model_cache_service", None)

    response = client_put(
        admin_client, {"models.civitai_api_key": "new-key"}
    )

    assert response.status_code == 200
    assert fake_dm.civitai_api_key == "new-key"


def client_put(admin_client, payload):
    client, _ = admin_client
    return client.put("/v1/admin/config", json=payload)


# ---------------------------------------------------------------------------
# Backend settings that previously had no admin UI (C2)
# ---------------------------------------------------------------------------

def test_backend_settings_are_writable_and_reported(admin_client):
    """generation.gguf_backend / sdcpp_binary / warmup_compile round-trip.

    These three settings existed in the config model but had no admin-panel
    field, and gguf_backend was not even returned by GET /v1/admin/config, so
    the panel could neither show nor change them. All three must be writable
    via PUT and reported by GET.
    """
    client, _ = admin_client

    response = client.put(
        "/v1/admin/config",
        json={
            "generation.gguf_backend": "sdcpp",
            "generation.sdcpp_binary": "/usr/local/bin/sd-cli",
            "generation.warmup_compile": False,
        },
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["changes"]) == 3

    data = client.get("/v1/admin/config").json()["generation"]
    assert data["gguf_backend"] == "sdcpp"
    assert data["sdcpp_binary"] == "/usr/local/bin/sd-cli"
    assert data["warmup_compile"] is False


def test_admin_ui_exposes_backend_settings():
    """The three backend settings must have data-key controls in admin.html."""
    import pathlib
    import re

    html = (
        pathlib.Path(__file__).parent.parent / "web" / "admin.html"
    ).read_text(encoding="utf-8")
    keys = set(re.findall(r'data-key="([^"]+)"', html))
    for key in (
        "generation.gguf_backend",
        "generation.sdcpp_binary",
        "generation.warmup_compile",
    ):
        assert key in keys, f"{key} has no admin control"
