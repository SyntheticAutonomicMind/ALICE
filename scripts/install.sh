#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright (c) 2025 Andrew Wyatt (Fewtarius)
#
# ALICE Installation Script
# Installs ALICE as a systemd service on Linux or a user LaunchAgent on macOS
#
# Linux usage:  sudo ./install.sh [--uninstall]
# macOS usage:  ./install.sh [--uninstall]

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

APP_NAME="alice"

# Detect OS first so we can set platform-appropriate paths
detect_os() {
    if [[ "$OSTYPE" == "darwin"* ]]; then
        OS="macos"
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        OS="linux"
    else
        echo -e "${RED}Unsupported operating system: $OSTYPE${NC}"
        exit 1
    fi
}

detect_os

# Platform-specific paths
if [[ "$OS" == "macos" ]]; then
    # macOS: user-local installation (no root required)
    INSTALL_DIR="${HOME}/Library/Application Support/${APP_NAME}"
    CONFIG_DIR="${HOME}/.config/${APP_NAME}"
    DATA_DIR="${HOME}/Library/Application Support/${APP_NAME}/data"
    LOG_DIR="${HOME}/Library/Logs/${APP_NAME}"
    SERVICE_USER="$(whoami)"
    SERVICE_GROUP="staff"
else
    # Linux: system-wide installation (requires root)
    INSTALL_DIR="/opt/${APP_NAME}"
    CONFIG_DIR="/etc/${APP_NAME}"
    DATA_DIR="/var/lib/${APP_NAME}"
    LOG_DIR="/var/log/${APP_NAME}"
    SERVICE_USER="${APP_NAME}"
    SERVICE_GROUP="${APP_NAME}"
fi

# Check if running as root
check_root() {
    if [[ $EUID -ne 0 ]]; then
        echo -e "${RED}This script must be run as root (use sudo)${NC}"
        exit 1
    fi
}

# Print status message
print_status() {
    echo -e "${GREEN}[*]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_error() {
    echo -e "${RED}[X]${NC} $1"
}

# Create system user
create_user() {
    print_status "Creating system user: ${SERVICE_USER}"
    
    if [[ "$OS" == "linux" ]]; then
        if ! id -u "${SERVICE_USER}" &>/dev/null; then
            useradd -r -s /bin/false -d "${INSTALL_DIR}" "${SERVICE_USER}"
        else
            print_warning "User ${SERVICE_USER} already exists"
        fi
    elif [[ "$OS" == "macos" ]]; then
        # On macOS, service runs as the current user via LaunchAgent
        print_status "macOS: Service will run as current user ($(whoami))"
    fi
}

# Create directories
create_directories() {
    print_status "Creating directories"
    
    mkdir -p "${INSTALL_DIR}"
    mkdir -p "${CONFIG_DIR}"
    mkdir -p "${LOG_DIR}"
    
    # On SteamOS, create data directory in offload partition
    if [[ -d /home/.steamos/offload ]]; then
        print_status "SteamOS detected - using offload partition for data"
        mkdir -p "/home/.steamos/offload/var/lib/${APP_NAME}/models/loras"
        mkdir -p "/home/.steamos/offload/var/lib/${APP_NAME}/images"
        mkdir -p "/home/.steamos/offload/var/lib/${APP_NAME}/data/auth"
    else
        mkdir -p "${DATA_DIR}/models/loras"
        mkdir -p "${DATA_DIR}/images"
        mkdir -p "${DATA_DIR}/data/auth"
    fi
    
    # Set permissions
    if [[ "$OS" == "linux" ]]; then
        chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${INSTALL_DIR}"
        chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${CONFIG_DIR}"
        chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${LOG_DIR}"
        
        if [[ -d /home/.steamos/offload ]]; then
            chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "/home/.steamos/offload/var/lib/${APP_NAME}"
        else
            chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${DATA_DIR}"
        fi
    fi
    
    chmod 755 "${INSTALL_DIR}"
    chmod 755 "${CONFIG_DIR}"
    chmod 755 "${DATA_DIR}" 2>/dev/null || true
    chmod 755 "${LOG_DIR}"
}

# Install application files
install_files() {
    print_status "Installing application files to ${INSTALL_DIR}"
    
    # Get script directory
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    SOURCE_DIR="$(dirname "${SCRIPT_DIR}")"
    
    # Copy source files
    cp -r "${SOURCE_DIR}/src" "${INSTALL_DIR}/"
    cp -r "${SOURCE_DIR}/web" "${INSTALL_DIR}/"
    cp "${SOURCE_DIR}/requirements.txt" "${INSTALL_DIR}/"
    
    # Set ownership on copied files
    if [[ "$OS" == "linux" ]]; then
        chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${INSTALL_DIR}"
    fi
    
    # Copy config if not exists
    if [[ ! -f "${CONFIG_DIR}/config.yaml" ]]; then
        print_status "Installing default configuration"
        cp "${SOURCE_DIR}/config.yaml" "${CONFIG_DIR}/config.yaml"
        
        # Update paths in config for system installation
        if [[ "$OS" == "linux" ]]; then
            sed -i "s|directory: .*models|directory: ${DATA_DIR}/models|g" "${CONFIG_DIR}/config.yaml"
            sed -i "s|images_directory: .*images|images_directory: ${DATA_DIR}/images|g" "${CONFIG_DIR}/config.yaml"
            sed -i "s|audio_directory: .*audio|audio_directory: ${DATA_DIR}/audio|g" "${CONFIG_DIR}/config.yaml"
            sed -i "s|gallery_file: .*gallery.json|gallery_file: ${DATA_DIR}/data/gallery.json|g" "${CONFIG_DIR}/config.yaml"
            sed -i "s|auth_directory: .*auth|auth_directory: ${DATA_DIR}/data/auth|g" "${CONFIG_DIR}/config.yaml"
            sed -i "s|database_path: .*model_cache.db|database_path: ${DATA_DIR}/data/model_cache.db|g" "${CONFIG_DIR}/config.yaml"
            sed -i "s|file: .*alice.log|file: ${LOG_DIR}/alice.log|g" "${CONFIG_DIR}/config.yaml"
            
            # Override port if SteamOS (port 8080 used by steamwebhelper, 8090 may conflict)
            if grep -q "steamos" /etc/os-release 2>/dev/null; then
                print_status "SteamOS detected - setting port to 9090 (avoiding steamwebhelper on 8080)"
                sed -i "s|port: 8090|port: 9090|g" "${CONFIG_DIR}/config.yaml"
            fi
            
            chown "${SERVICE_USER}:${SERVICE_GROUP}" "${CONFIG_DIR}/config.yaml"
        elif [[ "$OS" == "macos" ]]; then
            sed -i '' "s|directory: .*models|directory: ${DATA_DIR}/models|g" "${CONFIG_DIR}/config.yaml"
            sed -i '' "s|images_directory: .*images|images_directory: ${DATA_DIR}/images|g" "${CONFIG_DIR}/config.yaml"
            sed -i '' "s|audio_directory: .*audio|audio_directory: ${DATA_DIR}/audio|g" "${CONFIG_DIR}/config.yaml"
            sed -i '' "s|gallery_file: .*gallery.json|gallery_file: ${DATA_DIR}/data/gallery.json|g" "${CONFIG_DIR}/config.yaml"
            sed -i '' "s|auth_directory: .*auth|auth_directory: ${DATA_DIR}/data/auth|g" "${CONFIG_DIR}/config.yaml"
            sed -i '' "s|database_path: .*model_cache.db|database_path: ${DATA_DIR}/data/model_cache.db|g" "${CONFIG_DIR}/config.yaml"
            sed -i '' "s|file: .*alice.log|file: ${LOG_DIR}/alice.log|g" "${CONFIG_DIR}/config.yaml"
        fi
    else
        print_warning "Configuration already exists, skipping"
    fi
}

# Create Python virtual environment
create_venv() {
    print_status "Creating Python virtual environment"
    
    python3 -m venv "${INSTALL_DIR}/venv"
    
    print_status "Installing Python dependencies"
    "${INSTALL_DIR}/venv/bin/pip" install --upgrade pip
    
    # Detect platform and install appropriate PyTorch
    if [[ "$OS" == "macos" ]]; then
        # macOS: Apple Silicon uses MPS acceleration, Intel uses CPU
        ARCH="$(uname -m)"
        if [[ "$ARCH" == "arm64" ]]; then
            print_status "Apple Silicon (arm64) detected - installing PyTorch with MPS support"
            GPU_TYPE="mps"
            "${INSTALL_DIR}/venv/bin/pip" install torch torchvision torchaudio
        else
            print_status "Intel Mac detected - installing CPU PyTorch (no GPU acceleration)"
            GPU_TYPE="cpu"
            "${INSTALL_DIR}/venv/bin/pip" install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        fi
    else
        # Linux: detect GPU via lspci
        GPU_TYPE="cpu"
        if lspci 2>/dev/null | grep -iq "vga.*amd\|vga.*ati"; then
            print_status "AMD GPU detected - installing PyTorch with ROCm support"
            GPU_TYPE="amd"

            # Source the AMD GPU detection script so we install the correct
            # ROCm 10.1.0 multi-arch packages for the detected GPU architecture
            # (gfx1103 for Phoenix, gfx1151 for Strix Halo, etc.).
            SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
            source "${SCRIPT_DIR}/detect_amd_gpu.sh"
            local gpu_env=$(detect_amd_gpu)
            local gfx_arch=$(echo "$gpu_env" | grep PYTORCH_ROCM_ARCH | sed 's/export PYTORCH_ROCM_ARCH=//' | tr -d '"')

            if [[ "$gfx_arch" == "gfx1103" || "$gfx_arch" == "gfx1151" ]]; then
                # Phoenix (gfx1103) and Strix Halo (gfx1151) are supported by
                # the ROCm 10.1.0 multi-arch stable index via device extras.
                # This replaces the legacy TheRock nightly indices and all
                # their workarounds (--pre, --no-deps, manual rocm-sdk-libraries,
                # and the torchvision::nms _meta_registrations patch).
                print_status "Detected AMD GPU ($gfx_arch) - using ROCm 10.1.0 multi-arch packages"
                "${INSTALL_DIR}/venv/bin/pip" install \
                    --index-url https://stable.repo.amd.com/rocm/whl-next/ \
                    "torch[device-${gfx_arch}]==2.14.0+rocm10.1.0" \
                    "torchvision[device-${gfx_arch}]==0.28.0+rocm10.1.0" \
                    "torchaudio==2.11.0.3+rocm10.1.0"
            elif [[ "$gfx_arch" == "gfx90c" ]]; then
                # Cezanne/Renoir APUs (Ryzen 5000/4000 series) are not
                # supported by ROCm 10.1.0.  Fall back to CPU-only.
                print_warning "Detected AMD APU ($gfx_arch) - not supported by ROCm 10.1.0, using CPU-only PyTorch"
                "${INSTALL_DIR}/venv/bin/pip" install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
                GPU_TYPE="cpu"
            else
                # Other AMD GPUs (RDNA2/RDNA3/CDNA) - use ROCm 10.1.0 multi-arch
                # with device-all for broad architecture coverage.
                print_status "Detected AMD GPU ($gfx_arch) - using ROCm 10.1.0 multi-arch packages"
                "${INSTALL_DIR}/venv/bin/pip" install \
                    --index-url https://stable.repo.amd.com/rocm/whl-next/ \
                    "torch[device-all]==2.14.0+rocm10.1.0" \
                    "torchvision[device-all]==0.28.0+rocm10.1.0" \
                    "torchaudio==2.11.0.3+rocm10.1.0"
            fi
        elif lspci 2>/dev/null | grep -iq "vga.*nvidia"; then
            print_status "NVIDIA GPU detected - installing PyTorch with CUDA support"
            GPU_TYPE="nvidia"
            "${INSTALL_DIR}/venv/bin/pip" install torch torchvision torchaudio
        else
            print_warning "No supported GPU detected - installing CPU-only PyTorch"
            "${INSTALL_DIR}/venv/bin/pip" install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        fi
    fi
    
    # Install remaining dependencies (excluding torch packages from requirements.txt).
    # stable-audio-tools is installed with --no-deps first: its metadata pins
    # pandas==2.0.2, which has no Python 3.13 wheel and conflicts with the
    # pandas>=2.2.3 floor declared in requirements.txt. It also pulls flash-attn,
    # which needs a CUDA toolkit to build from source. Same approach as the Dockerfiles.
    "${INSTALL_DIR}/venv/bin/pip" install --no-deps stable-audio-tools
    "${INSTALL_DIR}/venv/bin/pip" install $(grep -vE "^#|^$|^stable-audio-tools" "${INSTALL_DIR}/requirements.txt")
    
    # Set ownership
    if [[ "$OS" == "linux" ]]; then
        chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${INSTALL_DIR}/venv"
    fi
    
    print_status "PyTorch installation complete (type: ${GPU_TYPE})"
}

# Build and install stable-diffusion.cpp (Vulkan backend)
build_sdcpp() {
    print_status "Building stable-diffusion.cpp with Vulkan support"
    
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    
    # Run build script
    if [[ -f "${SCRIPT_DIR}/build_sdcpp.sh" ]]; then
        INSTALL_PREFIX="${INSTALL_DIR}" bash "${SCRIPT_DIR}/build_sdcpp.sh"
        
        # Make sd-cli available system-wide
        if [[ -f "${INSTALL_DIR}/bin/sd-cli" ]]; then
            ln -sf "${INSTALL_DIR}/bin/sd-cli" /usr/local/bin/sd-cli
            print_status "sd-cli installed to /usr/local/bin/sd-cli"
        fi

        # Update config.yaml to point at the sd-cli binary and enable the vulkan backend
        if [[ -f "${CONFIG_DIR}/config.yaml" ]]; then
            sed -i "s|^  sdcpp_binary:.*|  sdcpp_binary: /usr/local/bin/sd-cli|" "${CONFIG_DIR}/config.yaml"
            # Enable the Vulkan backend by default – it works universally on AMD/NVIDIA/Intel
            sed -i "s|^  backend:.*|  backend: sdcpp|" "${CONFIG_DIR}/config.yaml"
            print_status "Config updated: backend=sdcpp, sdcpp_binary=/usr/local/bin/sd-cli"
        fi
    else
        print_warning "build_sdcpp.sh not found, skipping Vulkan backend build"
    fi
}

# Install systemd service (Linux)
install_systemd_service() {
    print_status "Installing systemd service"
    
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    SOURCE_DIR="$(dirname "${SCRIPT_DIR}")"
    
    # Check if running on SteamOS/Deck with offload partition
    if [[ -d /home/.steamos/offload ]]; then
        print_status "SteamOS detected - setting up offload mount for /var/lib/${APP_NAME}"
        
        # Create offload directory structure
        mkdir -p "/home/.steamos/offload/var/lib/${APP_NAME}"
        chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "/home/.steamos/offload/var/lib/${APP_NAME}"
        
        # Install mount unit if it exists
        if [[ -f "${SOURCE_DIR}/var-lib-${APP_NAME}.mount" ]]; then
            cp "${SOURCE_DIR}/var-lib-${APP_NAME}.mount" /etc/systemd/system/
            systemctl daemon-reload
            systemctl enable "var-lib-${APP_NAME}.mount"
            systemctl start "var-lib-${APP_NAME}.mount"
            print_status "Offload mount installed and started"
        fi
    fi
    
    # Install main service
    cp "${SOURCE_DIR}/${APP_NAME}.service" /etc/systemd/system/
    
    # Override health check port if config uses a non-default port
    local config_port=$(grep "^  port:" "${CONFIG_DIR}/config.yaml" 2>/dev/null | head -1 | awk '{print $2}')
    if [[ -n "$config_port" && "$config_port" != "8090" ]]; then
        sed -i "s|localhost:8080|localhost:${config_port}|g" "/etc/systemd/system/${APP_NAME}.service"
    fi
    
    # Set AMD GPU environment variables based on detected architecture
    # PYTORCH_ROCM_ARCH and HSA_OVERRIDE_GFX_VERSION must be set before
    # the Python process starts (they affect HSA runtime initialization)
    # NOTE: HSA_OVERRIDE_GFX_VERSION is NOT set for gfx1103 (Phoenix APU) on
    # ROCm 10.0+ because it causes hipErrorInvalidImage. Native gfx1103
    # kernel support makes the override unnecessary and harmful.
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    source "${SCRIPT_DIR}/detect_amd_gpu.sh"
    local gpu_env=$(detect_amd_gpu 2>/dev/null)
    local rocm_arch=$(echo "$gpu_env" | grep PYTORCH_ROCM_ARCH | sed 's/export PYTORCH_ROCM_ARCH=//' | tr -d '"')
    local hsa_ver=$(echo "$gpu_env" | grep HSA_OVERRIDE_GFX_VERSION | sed 's/export HSA_OVERRIDE_GFX_VERSION=//' | tr -d '"')
    
    if [[ -n "$rocm_arch" ]]; then
        # Insert PYTORCH_ROCM_ARCH after the MIOPEN_DEBUG_FIND_ALL line
        sed -i "/Environment=\"MIOPEN_DEBUG_FIND_ALL=0\"/a Environment=\"PYTORCH_ROCM_ARCH=${rocm_arch}\"" "/etc/systemd/system/${APP_NAME}.service"
        if [[ -n "$hsa_ver" ]]; then
            sed -i "/Environment=\"PYTORCH_ROCM_ARCH=${rocm_arch}\"/a Environment=\"HSA_OVERRIDE_GFX_VERSION=${hsa_ver}\"" "/etc/systemd/system/${APP_NAME}.service"
            print_status "Set ROCm GPU environment: PYTORCH_ROCM_ARCH=${rocm_arch}, HSA_OVERRIDE_GFX_VERSION=${hsa_ver}"
        else
            print_status "Set ROCm GPU environment: PYTORCH_ROCM_ARCH=${rocm_arch} (HSA_OVERRIDE not set - native gfx1103 support)"
        fi
    fi
    
    systemctl daemon-reload
    # Service is installed but NOT enabled by default
    # To enable: sudo systemctl enable alice
    # To start: sudo systemctl start alice
    
    print_status "Service installed (disabled by default). Start with: systemctl start ${APP_NAME}"
}

# Install launchd user service (macOS)
install_launchd_service() {
    print_status "Installing launchd user service (LaunchAgent)"
    
    LAUNCH_AGENT_DIR="${HOME}/Library/LaunchAgents"
    PLIST_PATH="${LAUNCH_AGENT_DIR}/com.alice.plist"
    
    mkdir -p "${LAUNCH_AGENT_DIR}"
    
    cat > "${PLIST_PATH}" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.alice</string>
    <key>ProgramArguments</key>
    <array>
        <string>${INSTALL_DIR}/venv/bin/python</string>
        <string>-m</string>
        <string>uvicorn</string>
        <string>src.main:app</string>
        <string>--host</string>
        <string>0.0.0.0</string>
        <string>--port</string>
        <string>8080</string>
    </array>
    <key>WorkingDirectory</key>
    <string>${INSTALL_DIR}</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>ALICE_CONFIG</key>
        <string>${CONFIG_DIR}/config.yaml</string>
        <key>PYTHONUNBUFFERED</key>
        <string>1</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/alice.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/alice.log</string>
</dict>
</plist>
EOF
    
    chmod 644 "${PLIST_PATH}"
    
    # Load the LaunchAgent for the current user session (no sudo required)
    launchctl load "${PLIST_PATH}" 2>/dev/null || true
    
    print_status "LaunchAgent installed and loaded"
    print_status "  Start:   launchctl start com.alice"
    print_status "  Stop:    launchctl stop com.alice"
    print_status "  Disable: launchctl unload ${PLIST_PATH}"
}

# Uninstall function
uninstall() {
    print_status "Uninstalling ${APP_NAME}"
    
    if [[ "$OS" == "linux" ]]; then
        # Stop and disable service
        systemctl stop "${APP_NAME}" 2>/dev/null || true
        systemctl disable "${APP_NAME}" 2>/dev/null || true
        rm -f "/etc/systemd/system/${APP_NAME}.service"
        systemctl daemon-reload
        
        # Remove user
        userdel "${SERVICE_USER}" 2>/dev/null || true
    elif [[ "$OS" == "macos" ]]; then
        PLIST_PATH="${HOME}/Library/LaunchAgents/com.alice.plist"
        launchctl unload "${PLIST_PATH}" 2>/dev/null || true
        rm -f "${PLIST_PATH}"
    fi
    
    # Remove directories (prompt for confirmation)
    echo ""
    read -p "Remove installation directory ${INSTALL_DIR}? [y/N] " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "${INSTALL_DIR}"
        print_status "Removed ${INSTALL_DIR}"
    fi
    
    read -p "Remove data directory ${DATA_DIR}? (WARNING: This deletes models and images) [y/N] " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "${DATA_DIR}"
        print_status "Removed ${DATA_DIR}"
    fi
    
    read -p "Remove configuration ${CONFIG_DIR}? [y/N] " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "${CONFIG_DIR}"
        print_status "Removed ${CONFIG_DIR}"
    fi
    
    read -p "Remove logs ${LOG_DIR}? [y/N] " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "${LOG_DIR}"
        print_status "Removed ${LOG_DIR}"
    fi
    
    print_status "Uninstallation complete"
}

# Main installation
install() {
    print_status "Installing ${APP_NAME}"
    echo ""
    
    create_user
    create_directories
    install_files
    create_venv
    if [[ "$OS" == "linux" ]]; then
        build_sdcpp  # Vulkan backend (Linux only)
    fi
    
    if [[ "$OS" == "linux" ]]; then
        install_systemd_service
    elif [[ "$OS" == "macos" ]]; then
        install_launchd_service
    fi
    
    echo ""
    print_status "Installation complete!"
    echo ""
    echo "Next steps:"
    echo "  1. Add Stable Diffusion models to: ${DATA_DIR}/models"
    echo "  2. Edit configuration if needed: ${CONFIG_DIR}/config.yaml"
    if [[ "$OS" == "linux" ]]; then
        echo "  3. Start the service: sudo systemctl start ${APP_NAME}"
        echo "  4. Check status: sudo systemctl status ${APP_NAME}"
        echo "  5. View logs: sudo journalctl -u ${APP_NAME} -f"
    elif [[ "$OS" == "macos" ]]; then
        echo "  3. Service is already running via LaunchAgent"
        echo "     Stop:  launchctl stop com.alice"
        echo "     Start: launchctl start com.alice"
        echo "  4. Check logs: tail -f ${LOG_DIR}/alice.log"
    fi
    echo ""
    echo "Web interface will be available at: http://localhost:8080/web/"
    echo "API documentation at: http://localhost:8080/docs"
    echo ""
    if [[ "$OS" == "linux" ]]; then
        echo "Backends installed:"
        echo "  - PyTorch (ROCm/CUDA/CPU)"
        echo "  - stable-diffusion.cpp (Vulkan - universal AMD support)"
    else
        echo "Backend installed:"
        echo "  - PyTorch (Apple MPS / CPU)"
    fi
}

# Entry point - detect_os already called at top of script
if [[ "$1" == "--uninstall" ]]; then
    if [[ "$OS" == "linux" ]]; then
        check_root
    fi
    uninstall
else
    if [[ "$OS" == "linux" ]]; then
        check_root
    fi
    install
fi
