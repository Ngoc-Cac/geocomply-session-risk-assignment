#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ! ${1:-} =~ ^(major|minor|patch)$ ]]; then
    printf 'Usage: %s major|minor|patch\n' "$0" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

status=$(git status --porcelain --untracked-files=normal)
if [[ -n $status ]]; then
    printf 'Release requires a clean working tree.\n' >&2
    exit 1
fi

version=$(uv version --bump "$1" --dry-run --short --no-sync)
tag="v$version"
if git show-ref --verify --quiet "refs/tags/$tag"; then
    printf 'Tag %s already exists.\n' "$tag" >&2
    exit 1
fi

uv version --bump "$1" --no-sync
git commit -m "Release $tag" -- pyproject.toml uv.lock
git tag -a "$tag" -m "Release $tag"

printf 'Created release commit and tag %s locally.\n' "$tag"
