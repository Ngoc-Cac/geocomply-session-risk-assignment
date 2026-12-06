#!/bin/sh
set -eu

CDPATH='' cd "$(dirname "$0")/../demo_api"
exec docker compose -f compose.yml -f compose.replay.yml up -d --build --wait
