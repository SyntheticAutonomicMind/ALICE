# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright (c) 2025 Andrew Wyatt (Fewtarius)

"""
ALICE Configuration Module

Handles loading and managing service configuration from YAML files.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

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
    max_storage_gb: int = Field(default=100, ge=1, description="Maximum storage in GB")
    retention_days: int = Field(default=7, ge=1, description="Image retention period in days")
    public_image_expiration_hours: int = Field(default=168, ge=1, description="Default expiration for public images (hours)")
    gallery_page_size: int = Field(default=100, ge=0, description="Number of images to display per page in gallery (use 0 for all)")
    audio_directory: Path = Field(default=Path("./audio"), description="Generated audio files directory")


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = Field(default="WARNING", description="Log level (WARNING, INFO, DEBUG)")
    file: Optional[Path] = Field(default=None, description="Log file path (null = console only)")
    max_size_mb: int = Field(default=100, description="Max log file size in MB")
    backup_count: int = Field(default=5, description="Number of backup log files")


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


def load_config(path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        path: Path to config file. If None, uses ALICE_CONFIG env var
              or defaults to ./config.yaml
    
    Returns:
        Config object with loaded settings
    """
    if path is None:
        path = os.environ.get("ALICE_CONFIG", "./config.yaml")
    
    config_path = Path(path)
    
    if config_path.exists():
        logger.info("Loading configuration from: %s", config_path)
        try:
            with open(config_path) as f:
                data = yaml.safe_load(f) or {}
            
            # Convert nested dicts to config objects
            return Config(
                server=ServerConfig(**data.get("server", {})),
                models=ModelsConfig(**data.get("models", {})),
                generation=GenerationConfig(**data.get("generation", {})),
                storage=StorageConfig(**data.get("storage", {})),
                logging=LoggingConfig(**data.get("logging", {})),
                model_cache=ModelCacheConfig(**data.get("model_cache", {})),
                audio=AudioConfig(**data.get("audio", {}))
            )
        except Exception as e:
            logger.warning("Failed to load config file: %s. Using defaults.", e)
            return Config()
    else:
        logger.info("Config file not found at %s. Using defaults.", config_path)
        return Config()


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
                handlers.append(logging.FileHandler(config.file))
        except Exception as e:
            # If file logging fails, continue with console-only logging
            print(f"Warning: Could not setup file logging: {e}", file=sys.stderr)
    
    # Configure root logger
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers
    )
    
    # Set level for uvicorn loggers
    logging.getLogger("uvicorn").setLevel(level)
    logging.getLogger("uvicorn.access").setLevel(level)
    
    if config.file:
        logger.info("Logging configured: level=%s, file=%s", config.level, config.file)
    else:
        logger.info("Logging configured: level=%s (console only)", config.level)


# Global config instance - loaded on import
config = load_config()
