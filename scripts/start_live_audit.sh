#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$REPO_ROOT/data/live/live_audit_collector.pid"
LOG_FILE="$REPO_ROOT/data/live/live_audit_collector.log"
PYTHON_BIN="$REPO_ROOT/pipeline/.venv/bin/python"
COLLECTOR="$REPO_ROOT/pipeline/live_audit_collector.py"

is_running() {
    if [[ ! -f "$PID_FILE" ]]; then
        return 1
    fi
    local pid
    pid="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
    if [[ -z "$pid" || ! "$pid" =~ ^[0-9]+$ ]]; then
        return 1
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
        return 1
    fi
    local cmd
    cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
    if [[ "$cmd" != *"live_audit_collector.py"* ]]; then
        return 1
    fi
    return 0
}

cmd_status() {
    if is_running; then
        local pid
        pid="$(tr -d '[:space:]' < "$PID_FILE")"
        echo "live_audit_collector is running (pid=$pid)"
        return 0
    fi
    echo "live_audit_collector is not running"
    return 1
}

cmd_stop() {
    if ! is_running; then
        rm -f "$PID_FILE"
        echo "live_audit_collector is not running"
        return 0
    fi
    local pid
    pid="$(tr -d '[:space:]' < "$PID_FILE")"
    echo "Stopping live_audit_collector (pid=$pid)..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f "$PID_FILE"
            echo "Stopped live_audit_collector (pid=$pid)"
            return 0
        fi
        sleep 0.5
    done
    echo "Force killing live_audit_collector (pid=$pid)..."
    kill -KILL "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
    return 0
}

cmd_start() {
    if is_running; then
        local pid
        pid="$(tr -d '[:space:]' < "$PID_FILE")"
        echo "live_audit_collector already running (pid=$pid)"
        return 0
    fi
    rm -f "$PID_FILE"
    mkdir -p "$REPO_ROOT/data/live"
    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "Error: Python interpreter not found at $PYTHON_BIN" >&2
        return 1
    fi
    if [[ ! -f "$COLLECTOR" ]]; then
        echo "Error: Collector script not found at $COLLECTOR" >&2
        return 1
    fi

    cd "$REPO_ROOT"
    # Strip ephemeral sandbox proxy and temporary CA bundle env vars so a
    # backgrounded daemon does not fail once the launching shell exits.
    unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
    local ca_var ca_val
    for ca_var in SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE; do
        ca_val="${!ca_var:-}"
        if [[ "$ca_val" == */tmp/* || "$ca_val" == */var/folders/* || "$ca_val" == *proxy_cert_* ]]; then
            unset "$ca_var"
        fi
    done

    nohup "$PYTHON_BIN" -u "$COLLECTOR" \
        --active-queries 10 \
        --base-url http://127.0.0.1:8080 \
        "$@" >> "$LOG_FILE" 2>&1 &
    local pid=$!
    echo "$pid" > "$PID_FILE"

    sleep 2
    if kill -0 "$pid" 2>/dev/null; then
        echo "Started live_audit_collector (pid=$pid, log=$LOG_FILE)"
        return 0
    fi

    echo "live_audit_collector failed to stay alive after 2s; last log lines:" >&2
    tail -n 30 "$LOG_FILE" >&2 || true
    rm -f "$PID_FILE"
    return 1
}

case "${1:-}" in
    --status)
        cmd_status
        ;;
    --stop)
        cmd_stop
        ;;
    --start)
        shift
        cmd_start "$@"
        ;;
    *)
        cmd_start "$@"
        ;;
esac
