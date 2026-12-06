#!/bin/sh
set -eu

CDPATH='' cd "$(dirname "$0")/../demo_api"
if [ ! -f .env ]; then
    random_bytes=$(od -An -N 24 -tx1 /dev/urandom)
    password=$(printf '%s' "$random_bytes" | tr -d '[:space:]')
    umask 077
    set -C
    printf 'POSTGRES_PASSWORD=%s\n' "$password" > .env
fi
