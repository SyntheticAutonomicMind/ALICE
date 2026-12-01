# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright (c) 2025 Andrew Wyatt (Fewtarius)

"""
ALICE Configuration Module

Handles loading and managing service configuration from YAML files.
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, get_args

import yaml
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

logger = logging.getLogger(__name__)


class ServerConfig(BaseModel):
    """Server configuration settings."""
    host: str = Field(default="0.0.0.0", description="Server bind address")
    port: int = Field(default=8080, description="Server port")
    api_key: Optional[str] = Field(default=None, description="Optional API key for authentication")
    require_auth: bool = Field(default=False, description="Require authentication for all endpoints")
    registration_mode: str = Field(default="disabled", description="User registration mode: open, invite, approval, disabled")
    session_timeout_seconds: int = Field(default=900, ge=60, le=86400, description="Session timeout in seconds (15 min default)")
    block_nsfw: bool = Field(default=True, description="Block NSFW content generation (admin configurable)")


class ModelsConfig(BaseModel):
    """Model management configuration."""
    directory: Path = Field(default=Path("./models"), description="Models directory path")
    auto_unload_timeout: int = Field(default=0, description="DEPRECATED: This setting is currently ignored. Models are unloaded based on memory pressure (vram_evict_threshold_gb / max_cached_models), not idle time. A deprecation warning is logged at startup if set > 0.")
    default_model: Optional[str] = Field(default=None, description="Default model name")
    civitai_api_key: Optional[str] = Field(default=None, description="CivitAI API key for downloads")
    huggingface_token: Optional[str] = Field(default=None, description="HuggingFace token for private models")


class GenerationConfig(BaseModel):
    """Image generation defaults."""
    default_steps: int = Field(default=25, ge=1, le=150, description="Default inference steps")
    default_guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0, description="Default guidance scale")
    default_scheduler: str = Field(default="dpm++_sde_karras", description="Default scheduler")
    max_concurrent: int = Field(default=1, ge=1, description="Max concurrent generations")
    request_timeout: int = Field(default=300, description="Request timeout in seconds")
    default_width: int = Field(default=512, ge=64, le=2048, description="Default image width")
    default_height: int = Field(default=512, ge=64, le=2048, description="Default image height")
    # Backend selection
    backend: str = Field(default="auto", description="Backend to use: 'auto', 'pytorch', 'vulkan'")
    gguf_backend: str = Field(default="auto", description="Backend for GGUF models: 'auto' (diffusers when supported, sd.cpp otherwise), 'pytorch', 'sdcpp'")
    sdcpp_binary: Optional[Path] = Field(default=None, description="Path to sd-cli binary (auto-detected if None)")
    sdcpp_threads: int = Field(default=8, ge=1, le=64, description="CPU threads for Vulkan backend")
    # PyTorch device settings
    force_cpu: bool = Field(default=False, description="Force CPU mode even if GPU is available")
    device_map: Optional[str] = Field(default=None, description="Device map for model loading. Use 'None' (default) for AMD Phoenix APU (gfx1103) to avoid hipErrorInvalidKernelFile. Use 'sequential' only for limited VRAM.")
    force_float32: bool = Field(default=False, description="Force float32 (required for some AMD GPUs)")
    force_bfloat16: bool = Field(default=False, description="Force bfloat16 (better for AMD Phoenix APU)")
    # Memory optimization settings (shared by PyTorch and Vulkan where applicable)
    enable_vae_slicing: bool = Field(default=True, description="Enable VAE slicing for lower memory usage (PyTorch only)")
    enable_vae_tiling: bool = Field(default=False, description="Enable VAE tiling for very large images (PyTorch recommended, Vulkan only for >2048px - slower otherwise)")
    enable_model_cpu_offload: bool = Field(default=False, description="Enable model CPU offload (both backends - slower but uses less VRAM)")
    enable_sequential_cpu_offload: bool = Field(default=False, description="Enable sequential CPU offload (PyTorch only - slowest, minimum VRAM)")
    enable_mmap: bool = Field(default=False, description="Memory-map model weights (Vulkan only - can reduce RAM usage)")
    keep_clip_on_cpu: bool = Field(default=False, description="Keep CLIP encoder in CPU (Vulkan only - for low VRAM)")
    attention_slice_size: Optional[str] = Field(default="auto", description="Attention slice size: 'auto', 'max', or number (PyTorch only)")
    # AMD gfx1103 workaround: decode VAE on CPU to prevent GPU hang during decode
    vae_decode_cpu: bool = Field(default=False, description="Decode VAE on CPU (Vulkan: fixes GPU hang on AMD gfx1103)")
    # Performance optimization settings
    enable_torch_compile: bool = Field(default=False, description="Enable torch.compile for UNet (PyTorch 2.0+, 30-50% speedup after warmup)")
    torch_compile_mode: str = Field(default="reduce-overhead", description="Torch compile mode: 'default', 'reduce-overhead', 'max-autotune'")
    warmup_compile: bool = Field(default=True, description="Run a dummy inference after torch.compile so Inductor codegen happens at model load rather than inside the first user request (PyTorch backend only)")
    # Advanced Vulkan optimizations
    diffusion_conv_direct: bool = Field(default=False, description="Use direct conv2d in diffusion model (Vulkan only - NOT recommended, slower)")
    vae_conv_direct: bool = Field(default=True, description="Use direct conv2d in VAE model (Vulkan only - RECOMMENDED, 3x faster VAE decode)")
    circular: bool = Field(default=False, description="Enable circular padding for seamless/tiling images (Vulkan only)")
    # Flash attention - uses COOPMAT1 on AMD, faster AND uses less memory
    enable_flash_attention: bool = Field(default=True, description="Enable flash attention in diffusion model (Vulkan only - faster AND lower memory on AMD with COOPMAT1)")
# Disconnect handling
    cancel_on_disconnect: bool = Field(
        default_factory=lambda: os.environ.get("ALICE_CANCEL_ON_DISCONNECT", "false").lower() in ("true", "1", "yes"),
        description="Cancel generation if client disconnects before completion (default: False to allow background completion and gallery saving)"
    )
    # Multi-model caching (PyTorch backend only)
    max_cached_models: int = Field(default=2, ge=1, le=16, description="Maximum number of models to keep in GPU memory simultaneously (PyTorch backend only). When the limit is reached, the least-recently-used model is offloaded to CPU RAM. The model a request is waiting on is never the one evicted.")
    vram_evict_threshold_gb: float = Field(default=2.0, ge=0.0, description="Minimum free VRAM in GB before cached models are offloaded (PyTorch backend only). Set to 0 to disable VRAM-based eviction (relies on max_cached_models only).")
    max_cpu_cached_models: int = Field(default=8, ge=0, le=64, description="Maximum models to keep in CPU RAM after VRAM eviction (PyTorch backend only). 0 disables CPU offload entirely. This is a count ceiling only: warm models are also bounded by a memory budget of 35%% of physical RAM, so the effective limit is lower for large models and on machines with less memory.")


class StorageConfig(BaseModel):
    """Image storage configuration."""
    images_directory: Path = Field(default=Path("./images"), description="Generated images directory")
    gallery_file: Path = Field(default=Path("./data/gallery.json"), description="Gallery metadata storage file")
    auth_directory: Path = Field(default=Path("./data/auth"), description="Authentication data directory")
    max_storage_gb: int = Field(
        default=100,
        ge=1,
        description="DEPRECATED and not enforced. Nothing prunes the gallery by size yet.",
    )
    retention_days: int = Field(
        default=7,
        ge=1,
        description="DEPRECATED and not enforced. Expiry comes from public_image_expiration_hours.",
    )
    public_image_expiration_hours: int = Field(default=168, ge=1, description="Default expiration for public images (hours)")
    gallery_page_size: int = Field(default=100, ge=0, description="Number of images to display per page in gallery (use 0 for all)")
    audio_directory: Path = Field(default=Path("./audio"), description="Generated audio files directory")


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = Field(default="WARNING", description="Log level (WARNING, INFO, DEBUG)")
    file: Optional[Path] = Field(default=None, description="Log file path (null = console only)")
    max_size_mb: int = Field(default=100, ge=1, le=10240, description="Max log file size in MB")
    backup_count: int = Field(default=5, ge=0, le=100, description="Number of backup log files")


class ModelCacheConfig(BaseModel):
    """Model catalog caching configuration."""
    enabled: bool = Field(default=True, description="Enable model catalog caching")
    database_path: Path = Field(default=Path("./data/model_cache.db"), description="SQLite database path")
    sync_on_startup: bool = Field(default=False, description="Sync catalogs on server startup (disabled by default to avoid blocking)")
    sync_interval_hours: int = Field(default=24, ge=1, description="Auto-sync interval in hours")
    civitai_page_limit: Optional[int] = Field(default=None, description="Max pages to fetch from CivitAI (null = all)")
    huggingface_limit: int = Field(default=10000, ge=100, description="Max models to fetch from HuggingFace")


class AudioConfig(BaseModel):
    """Audio generation configuration.  See docs/AUDIO-GENERATION.md."""
    enabled: bool = Field(default=True, description="Enable /v1/audio/* endpoints")
    # Defaults when request omits them
    default_model: str = Field(default="stable-audio-open-1.0", description="Default model id when client doesn't pick one")
    default_seconds: int = Field(default=30, ge=1, le=300, description="Default clip length in seconds")
    default_steps: int = Field(default=100, ge=1, le=500, description="Default diffusion steps")
    default_cfg_scale: float = Field(default=7.0, ge=0.0, le=20.0, description="Default classifier-free guidance scale")
    # Concurrency + VRAM behaviour
    max_concurrent: int = Field(default=1, ge=1, le=8, description="Maximum concurrent audio generations")
    unload_after_generate: bool = Field(
        default=True,
        description="Drop the audio model after each generation so image generation can resume without manual eviction.  Disable if you plan to chain many audio requests and want to amortise load cost.",
    )
    request_timeout_seconds: int = Field(default=1800, ge=30, le=7200, description="Per-request timeout for audio generation (1800s default — MiniMax-Music3 full songs can take 15-20 min)")
    # Hardware knobs (mirror the image generation flags so we don't
    # surprise users on the same hardware).
    force_fp32: bool = Field(default=False, description="Force float32 (rare; required for some AMD APUs)")
    vae_decode_cpu: bool = Field(default=False, description="Decode VAE on CPU (AMD gfx1103 workaround)")


class Config(BaseModel):
    """Main configuration container."""
    server: ServerConfig = Field(default_factory=ServerConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    model_cache: ModelCacheConfig = Field(default_factory=ModelCacheConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)


_SECTION_MODELS: Dict[str, type[BaseModel]] = {
    "server": ServerConfig,
    "models": ModelsConfig,
    "generation": GenerationConfig,
    "storage": StorageConfig,
    "logging": LoggingConfig,
    "model_cache": ModelCacheConfig,
    "audio": AudioConfig,
}

# Problems hit while loading the config file.  load_config() runs at import
# time, before setup_logging() has attached a handler, so anything logged here
# would be discarded.  Record instead, and let main.py emit the list once
# logging is configured.
_LOAD_PROBLEMS: List[str] = []

# Path the running configuration was loaded from.  The admin endpoints edit
# this exact file so a saved change lands where the loader reads it, instead
# of a different candidate path found by a second search order.
_CONFIG_PATH: Optional[Path] = None


def get_config_path() -> Optional[Path]:
    """Return the config file the running service loaded, if any.

    Falls back to the loader's own resolution rule (``ALICE_CONFIG`` or
    ``./config.yaml``) when the config was never loaded from disk.
    """
    if _CONFIG_PATH is not None:
        return _CONFIG_PATH
    env_path = os.environ.get("ALICE_CONFIG")
    candidate = Path(env_path) if env_path else Path("./config.yaml")
    return candidate if candidate.exists() else None


def get_load_problems() -> List[str]:
    """Return problems recorded while loading the configuration file."""
    return list(_LOAD_PROBLEMS)


def _record_problem(message: str) -> None:
    """Record a config load problem for later reporting.

    Deliberately does not log: no handler exists yet, and logging now would
    duplicate the message when main.py reports the list.
    """
    _LOAD_PROBLEMS.append(message)


class ConfigUpdateError(ValueError):
    """Raised when a settings update names an unknown key or holds a bad value."""


def validate_setting(section: str, setting: str, value: Any) -> Any:
    """Validate one settings value and return it coerced to the declared type.

    Uses the same Pydantic model the loader uses, so a value accepted here
    behaves identically after a restart.

    Args:
        section: Config section name, e.g. ``generation``.
        setting: Field name within the section, e.g. ``max_concurrent``.
        value: Raw value, typically from a JSON request body.

    Returns:
        The coerced value.

    Raises:
        ConfigUpdateError: If the section or setting is unknown, or the value
            violates the field's type or constraints.
    """
    model = _SECTION_MODELS.get(section)
    if model is None:
        raise ConfigUpdateError(
            f"unknown config section '{section}'"
        )
    field = model.model_fields.get(setting)
    if field is None:
        raise ConfigUpdateError(
            f"unknown setting '{section}.{setting}'"
        )
    # HTML form controls submit "" for "unset".  Map it to None on optional
    # fields so an empty input clears the value instead of storing a blank
    # string that the loader would then coerce into the wrong type.
    if value == "" and type(None) in get_args(field.annotation):
        value = None
    if field.metadata:
        adapter = TypeAdapter(Annotated[field.annotation, *field.metadata])
    else:
        adapter = TypeAdapter(field.annotation)
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        details = "; ".join(err["msg"] for err in exc.errors())
        raise ConfigUpdateError(f"{section}.{setting}: {details}") from exc


def _parse_section(name: str, raw: Any) -> BaseModel:
    """Build one config section, falling back per-field on invalid values.

    A single bad value must not discard the rest of the file, which is what
    happened before: one validation error replaced the whole config with
    defaults, silently dropping the API key, paths and auth settings.

    Args:
        name: Section name.
        raw: Raw value from the YAML document.

    Returns:
        A populated section model.
    """
    model = _SECTION_MODELS[name]
    if raw is None:
        return model()
    if not isinstance(raw, dict):
        _record_problem(
            f"config section '{name}' is not a mapping (got {type(raw).__name__}); using defaults"
        )
        return model()
    try:
        return model(**raw)
    except ValidationError as exc:
        invalid = {
            str(err["loc"][0])
            for err in exc.errors()
            if err.get("loc")
        }
        cleaned = {k: v for k, v in raw.items() if k not in invalid}
        try:
            section = model(**cleaned)
        except ValidationError as fatal:
            _record_problem(
                f"config section '{name}' could not be parsed ({fatal}); using defaults"
            )
            return model()
        for key in sorted(invalid):
            _record_problem(
                f"config value {name}.{key} = {raw[key]!r} is invalid; using the default"
            )
        return section


def load_config(path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file.

    Each section is validated independently, so an invalid value in one
    section costs only that field rather than the entire configuration.

    Args:
        path: Path to config file. If None, uses ALICE_CONFIG env var
              or defaults to ./config.yaml

    Returns:
        Config object with loaded settings
    """
    _LOAD_PROBLEMS.clear()
    global _CONFIG_PATH

    if path is None:
        path = os.environ.get("ALICE_CONFIG", "./config.yaml")

    config_path = Path(path)
    _CONFIG_PATH = config_path

    if not config_path.exists():
        logger.info("Config file not found at %s. Using defaults.", config_path)
        return Config()

    logger.info("Loading configuration from: %s", config_path)
    try:
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    except Exception as exc:
        _record_problem(
            f"could not read config file {config_path}: {exc}; using defaults"
        )
        return Config()

    if not isinstance(data, dict):
        _record_problem(
            f"config file {config_path} does not contain a mapping; using defaults"
        )
        return Config()

    for name in data:
        if name not in _SECTION_MODELS:
            _record_problem(f"config file contains unknown section '{name}'; ignoring it")

    return Config(
        **{name: _parse_section(name, data.get(name)) for name in _SECTION_MODELS}
    )


def _stdout_is_file(path: Path) -> bool:
    """Return True when stdout already points at ``path``.

    Under systemd the unit redirects stdout/stderr to the log file, so adding
    a FileHandler for the same path writes every record twice.

    Args:
        path: Log file path to compare against stdout.

    Returns:
        True if stdout resolves to the same file as ``path``.
    """
    try:
        return os.path.samefile(path, "/proc/self/fd/1")
    except (OSError, ValueError):
        return False


def setup_logging(config: LoggingConfig) -> None:
    """
    Configure logging based on configuration.
    
    Args:
        config: Logging configuration settings
    """
    # Get log level
    level = getattr(logging, config.level.upper(), logging.INFO)
    
    # Setup handlers - always include console
    handlers = [logging.StreamHandler()]
    
    # Add file handler only if file path is configured and writable
    if config.file:
        try:
            # Create log directory if needed
            log_dir = config.file.parent
            log_dir.mkdir(parents=True, exist_ok=True)
            # Check if file is writable before creating handler
            # (avoids noisy permission errors when running under systemd
            # which already captures stdout/stderr to the same log file)
            if config.file.exists() and not os.access(config.file, os.W_OK):
                logger.warning(
                    "Log file %s exists but is not writable, using console-only logging",
                    config.file
                )
            elif not os.access(log_dir, os.W_OK):
                logger.warning(
                    "Log directory %s is not writable, using console-only logging",
                    log_dir
                )
            elif _stdout_is_file(config.file):
                # systemd already redirects stdout here; a FileHandler would
                # duplicate every record.
                pass
            else:
                handlers.append(
                    logging.handlers.RotatingFileHandler(
                        config.file,
                        maxBytes=config.max_size_mb * 1024 * 1024,
                        backupCount=config.backup_count,
                    )
                )
        except Exception as e:
            # If file logging fails, continue with console-only logging
            print(f"Warning: Could not setup file logging: {e}", file=sys.stderr)
    
    # Configure root logger
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers
    )

    # basicConfig() is a no-op once the root logger has handlers, which is the
    # case by the time an admin changes logging.level at runtime.  Apply the
    # level explicitly so the change actually takes effect.
    root = logging.getLogger()
    root.setLevel(level)
    for handler in root.handlers:
        handler.setLevel(level)

    # Set level for uvicorn loggers
    logging.getLogger("uvicorn").setLevel(level)
    logging.getLogger("uvicorn.access").setLevel(level)
    
    if config.file:
        logger.info(
            "Logging configured: level=%s, file=%s, rotate at %dMB keeping %d backups",
            config.level,
            config.file,
            config.max_size_mb,
            config.backup_count,
        )
    else:
        logger.info("Logging configured: level=%s (console only)", config.level)


# Global config instance - loaded on import
config = load_config()
