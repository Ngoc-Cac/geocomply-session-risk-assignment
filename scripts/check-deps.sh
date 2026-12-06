#!/bin/sh
set -eu

fail() {
    printf 'Error: %s\n' "$1" >&2
    exit 1
}

case "${1:-}" in
    demo)
        command -v docker >/dev/null 2>&1 || fail 'Docker is required to run the demo.'
        docker compose version >/dev/null 2>&1 || fail 'Install Docker Compose to run the demo.'
        docker info >/dev/null || fail 'Start Docker and make sure you can access its daemon.'
        if ! command -v uv >/dev/null 2>&1; then
            printf 'Warning: uv is not installed. The demo can run without it; local library setup and the dashboard require it.\n' >&2
        fi
        ;;
    library)
        command -v uv >/dev/null 2>&1 || fail 'Install uv before running make library-setup.'
        ;;
    *)
        printf 'Usage: %s demo|library\n' "$0" >&2
        exit 2
        ;;
esac
