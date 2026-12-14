#!/usr/bin/env bash
set -euo pipefail

# Heeler Weather Network — Native Desktop Builder (Linux & Windows via Tauri v2)
# Usage:
#   ./infra/scripts/build-desktop.sh              # Build native Linux (.rpm & .AppImage)
#   ./infra/scripts/build-desktop.sh --rpm        # Build Fedora .rpm only (fastest)
#   ./infra/scripts/build-desktop.sh --dev        # Launch interactive desktop dev window
#   ./infra/scripts/build-desktop.sh --windows    # Cross-compile Windows .exe (requires cargo-xwin + nsis)

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DESKTOP_DIR="$ROOT_DIR/desktop"
MODE="${1:---linux}"

check_linux_deps() {
    local missing=()
    for pc in webkit2gtk-4.1 gtk+-3.0 libsoup-3.0 librsvg-2.0; do
        if ! pkg-config --exists "$pc" 2>/dev/null; then
            missing+=("$pc")
        fi
    done
    if ! pkg-config --exists ayatana-appindicator3-0.1 2>/dev/null && ! pkg-config --exists appindicator3-0.1 2>/dev/null; then
        missing+=("libappindicator-gtk3-devel")
    fi

    if (( ${#missing[@]} > 0 )); then
        echo "Missing Fedora development libraries for Tauri v2: ${missing[*]}" >&2
        echo "" >&2
        echo "Install them once on Fedora with:" >&2
        echo "  sudo dnf install -y webkit2gtk4.1-devel gtk3-devel libsoup3-devel libappindicator-gtk3-devel librsvg2-devel openssl-devel patchelf" >&2
        exit 1
    fi
}

echo "==> Ensuring Tauri CLI is installed in desktop/..."
cd "$DESKTOP_DIR"
if [[ ! -d node_modules/@tauri-apps/cli ]]; then
    pnpm install
fi

case "$MODE" in
    --dev)
        check_linux_deps
        echo "==> Launching Heeler Weather Network desktop in dev mode..."
        pnpm exec tauri dev
        ;;
    --rpm)
        check_linux_deps
        echo "==> Building Fedora native .rpm package..."
        pnpm exec tauri build --bundles rpm
        echo ""
        echo "Built RPM installer(s):"
        ls -lh "$DESKTOP_DIR/src-tauri/target/release/bundle/rpm/"*.rpm
        ;;
    --windows)
        if ! command -v cargo-xwin >/dev/null 2>&1 || ! command -v makensis >/dev/null 2>&1; then
            echo "Windows cross-compilation from Linux requires cargo-xwin, llvm/lld, and nsis:" >&2
            echo "  sudo dnf install -y nsis lld llvm" >&2
            echo "  rustup target add x86_64-pc-windows-msvc" >&2
            echo "  cargo install --locked cargo-xwin" >&2
            echo "" >&2
            echo "Tip: Or push a git tag (v1.0.0) to let .github/workflows/build-desktop.yml build Windows .exe & .msi automatically." >&2
            exit 1
        fi
        echo "==> Cross-compiling Windows x86_64 NSIS installer (.exe)..."
        pnpm exec tauri build --runner cargo-xwin --target x86_64-pc-windows-msvc --bundles nsis
        echo ""
        echo "Built Windows installer(s):"
        ls -lh "$DESKTOP_DIR/src-tauri/target/x86_64-pc-windows-msvc/release/bundle/nsis/"*.exe
        ;;
    --linux|*)
        check_linux_deps
        BUNDLES="rpm"
        if command -v patchelf >/dev/null 2>&1; then
            BUNDLES="rpm,appimage"
        fi
        echo "==> Building native Linux installer(s): $BUNDLES ..."
        pnpm exec tauri build --bundles "$BUNDLES"
        echo ""
        echo "Built Linux installers:"
        find "$DESKTOP_DIR/src-tauri/target/release/bundle" -maxdepth 2 \( -name '*.rpm' -o -name '*.AppImage' -o -name '*.deb' \) -exec ls -lh {} +
        ;;
esac
