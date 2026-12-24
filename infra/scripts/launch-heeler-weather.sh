#!/usr/bin/env bash
set -euo pipefail

APP_NAME="Heeler Weather Network"
APP_URL="http://127.0.0.1:8000/"
OLLAMA_URL="http://127.0.0.1:11434/api/tags"
OLLAMA_SURGE_URL="http://127.0.0.1:11435/api/tags"
HEALTH_URL="http://127.0.0.1:8000/api/health"
MONITOR_URL="http://127.0.0.1:8787/"
ICON_PATH="/home/HeelerWN/Desktop/HeelerWN AI systm/infra/assets/heeler-weather-icon.svg"
ACTION="${1:-start}"

notify() {
    local title="$1"
    local body="$2"
    local urgency="${3:-normal}"
    if command -v notify-send >/dev/null 2>&1; then
        notify-send -u "$urgency" -a "$APP_NAME" -i "$ICON_PATH" "$title" "$body" || true
    fi
}

show_error() {
    local msg="$1"
    notify "$APP_NAME — Startup Error" "$msg" critical
    if command -v kdialog >/dev/null 2>&1; then
        kdialog --title "$APP_NAME" --error "$msg" || true
    fi
    exit 1
}

wait_for_http() {
    local url="$1"
    local timeout_sec="$2"
    local elapsed=0
    while (( elapsed < timeout_sec )); do
        if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    return 1
}

has_unit() {
    systemctl --user list-unit-files "$1" --no-legend 2>/dev/null | grep -q "$1" \
        || systemctl --user cat "$1" >/dev/null 2>&1
}

is_3gpu_single_pool() {
    local quadlet="$HOME/.config/containers/systemd/ollama.container"
    [[ -f "$quadlet" ]] && grep -q "AddDevice=nvidia.com/gpu=all" "$quadlet" 2>/dev/null
}

do_status() {
    local ollama_state ollama_aux_state heeler_state cf_state mon_state
    local ollama_info ollama_aux_info health_info mon_info
    ollama_state="$(systemctl --user is-active ollama.service 2>/dev/null || echo inactive)"
    heeler_state="$(systemctl --user is-active heeler-weather.service 2>/dev/null || echo inactive)"

    if curl -fsS --max-time 2 "$OLLAMA_URL" >/dev/null 2>&1; then
        ollama_info="Online (127.0.0.1:11434)"
    else
        ollama_info="Offline ($ollama_state)"
    fi

    ollama_aux_info=""
    if has_unit ollama-aux.service; then
        ollama_aux_state="$(systemctl --user is-active ollama-aux.service 2>/dev/null || echo inactive)"
        if curl -fsS --max-time 2 "$OLLAMA_SURGE_URL" >/dev/null 2>&1; then
            ollama_aux_info=$'\n'"Ollama Surge AI (RTX 4060 Ti): Online (127.0.0.1:11435)"
        elif is_3gpu_single_pool; then
            ollama_aux_info=$'\n'"Ollama Surge AI (RTX 4060 Ti): Standby (3-GPU single-pool mode)"
        else
            ollama_aux_info=$'\n'"Ollama Surge AI (RTX 4060 Ti): Offline ($ollama_aux_state)"
        fi
    fi

    if curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
        health_info="Online ($APP_URL)"
    else
        health_info="Offline ($heeler_state)"
    fi

    cf_state=""
    if has_unit cloudflared.service; then
        cf_state=$'\n'"Cloudflare Tunnel: $(systemctl --user is-active cloudflared.service 2>/dev/null || echo inactive)"
    fi

    mon_info=""
    if has_unit heeler-ai-monitor.service; then
        mon_state="$(systemctl --user is-active heeler-ai-monitor.service 2>/dev/null || echo inactive)"
        if curl -fsS --max-time 2 "$MONITOR_URL" >/dev/null 2>&1; then
            mon_info=$'\n'"Heeler AI Live Monitor: Online ($MONITOR_URL)"
        else
            mon_info=$'\n'"Heeler AI Live Monitor: Offline ($mon_state)"
        fi
    fi

    local summary
    summary="Ollama Primary GPU Pool: $ollama_info${ollama_aux_info}
Heeler Rust Backend & Web App: $health_info${cf_state}${mon_info}

Auto-Start on Reboot (systemd linger): $(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo unknown)"

    if command -v kdialog >/dev/null 2>&1; then
        kdialog --title "$APP_NAME — Status" --msgbox "$summary" || true
    else
        echo "$summary"
    fi
}

do_stop() {
    notify "$APP_NAME" "Stopping Heeler Weather Network, Ollama GPU Pools, Tunnel & AI Monitor..."
    systemctl --user stop heeler-weather.service 2>/dev/null || true
    systemctl --user stop ollama.service 2>/dev/null || true
    if has_unit ollama-aux.service; then
        systemctl --user stop ollama-aux.service 2>/dev/null || true
    fi
    if has_unit cloudflared.service; then
        systemctl --user stop cloudflared.service 2>/dev/null || true
    fi
    if has_unit heeler-ai-monitor.service; then
        systemctl --user stop heeler-ai-monitor.service 2>/dev/null || true
    fi
    notify "$APP_NAME" "All services stopped cleanly. All GPU VRAM released."
}

do_start() {
    local mode="${1:-start}"

    if [[ "$mode" == "restart" ]]; then
        notify "$APP_NAME" "Restarting Ollama GPU Pools, Heeler Weather Network & AI Monitor..."
    else
        notify "$APP_NAME" "Starting Ollama GPU Pools, Heeler Weather Network & AI Monitor..."
    fi

    # Reload user systemd daemon in case Quadlet units need regeneration after boot
    systemctl --user daemon-reload || true

    # 1. Start or restart Ollama Primary GPU Pool
    if [[ "$mode" == "restart" ]]; then
        if ! systemctl --user restart ollama.service; then
            show_error "Failed to restart ollama.service. Check: journalctl --user -u ollama.service -n 30"
        fi
    elif ! systemctl --user is-active --quiet ollama.service; then
        if ! systemctl --user start ollama.service; then
            show_error "Failed to start ollama.service. Check: journalctl --user -u ollama.service -n 30"
        fi
    fi

    # 1b. Start or restart Ollama Surge AI Pool (RTX 4060 Ti on :11435) unless intentionally in 3-GPU single-pool mode
    if has_unit ollama-aux.service && ! is_3gpu_single_pool; then
        if [[ "$mode" == "restart" ]]; then
            systemctl --user restart ollama-aux.service 2>/dev/null || true
        elif ! systemctl --user is-active --quiet ollama-aux.service; then
            systemctl --user start ollama-aux.service 2>/dev/null || true
        fi
    fi

    # Wait up to 60s for Primary Ollama API (container startup + GPU init after reboot)
    if ! wait_for_http "$OLLAMA_URL" 60; then
        notify "$APP_NAME" "Ollama is still warming up — starting Heeler Weather (NWS failover active until ready)..."
    fi
    if has_unit ollama-aux.service && ! is_3gpu_single_pool; then
        wait_for_http "$OLLAMA_SURGE_URL" 15 || true
    fi

    # 2. Start or restart Heeler Weather Rust backend + autonomous scheduler + frontend
    if [[ "$mode" == "restart" ]]; then
        if ! systemctl --user restart heeler-weather.service; then
            show_error "Failed to restart heeler-weather.service. Check: journalctl --user -u heeler-weather.service -n 30"
        fi
    elif ! systemctl --user is-active --quiet heeler-weather.service; then
        if ! systemctl --user start heeler-weather.service; then
            show_error "Failed to start heeler-weather.service. Check: journalctl --user -u heeler-weather.service -n 30"
        fi
    fi

    # 3. Start optional Cloudflare Tunnel user service if configured
    if has_unit cloudflared.service; then
        if [[ "$mode" == "restart" ]]; then
            systemctl --user restart cloudflared.service 2>/dev/null || true
        elif ! systemctl --user is-active --quiet cloudflared.service; then
            systemctl --user start cloudflared.service 2>/dev/null || true
        fi
    fi

    # 4. Start or restart Local AI & System Monitor (127.0.0.1:8787)
    if has_unit heeler-ai-monitor.service; then
        if [[ "$mode" == "restart" ]]; then
            systemctl --user restart heeler-ai-monitor.service 2>/dev/null || true
        elif ! systemctl --user is-active --quiet heeler-ai-monitor.service; then
            systemctl --user start heeler-ai-monitor.service 2>/dev/null || true
        fi
    fi

    # Wait up to 30s for Heeler Weather HTTP server to respond
    if ! wait_for_http "$HEALTH_URL" 30; then
        local log_tail
        log_tail="$(journalctl --user -u heeler-weather.service -n 10 --no-pager 2>/dev/null || true)"
        show_error "Heeler Weather Network did not respond on $APP_URL within 30 seconds.\n\nRecent log:\n$log_tail"
    fi

    notify "$APP_NAME — Online" "All services running! Opening $APP_URL in your browser..."

    if [[ "${HEELER_NO_BROWSER:-0}" != "1" ]] && command -v xdg-open >/dev/null 2>&1; then
        nohup xdg-open "$APP_URL" >/dev/null 2>&1 &
    fi
}

case "$ACTION" in
    start)
        do_start start
        ;;
    restart)
        do_start restart
        ;;
    stop)
        do_stop
        ;;
    status)
        do_status
        ;;
    *)
        echo "Usage: $0 {start|restart|stop|status}" >&2
        exit 2
        ;;
esac
