#!/usr/bin/env bash
set -euo pipefail
umask 077

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
provenance="$project/third_party/upstream"

read_source() {
  local component="$1"
  case "$component" in
    vllm|lmcache|lmcache_inprocess) ;;
    *) printf 'Unknown upstream source %s\n' "$component" >&2; return 2 ;;
  esac
  source_path="third_party/checkouts/$component"
  commit_file="$provenance/$component.commit"
  read -r pin tree < <(awk -F '\t' -v name="$component" '$1 == name { print $2, $3 }' \
    "$provenance/sources.tsv")
  [[ "$pin" =~ ^[0-9a-f]{40}$ && "$tree" =~ ^[0-9a-f]{40}$ ]]
}

verify_snapshot() {
  if [[ -e "$project/$source_path/.git" ||
        "$(git -C "$project" rev-parse "HEAD:$source_path")" != "$tree" ||
        "$(git -C "$project" hash-object -t commit "$commit_file")" != "$pin" ||
        "$(sed -n '1s/^tree //p' "$commit_file")" != "$tree" ||
        -n "$(git -C "$project" status --porcelain=v1 --untracked-files=all --ignored=matching -- \
          "$source_path" "$provenance/sources.tsv" "$commit_file")" ]]; then
    printf 'Upstream snapshot verification failed for %s\n' "$source_path" >&2
    return 1
  fi
  printf '%s %s %s clean tracked snapshot\n' "$source_path" "$pin" "$tree"
}

if [[ $# != 1 || "$1" != verify ]]; then
  printf 'Usage: %s verify\n' "$0" >&2
  exit 2
fi

for component in vllm lmcache lmcache_inprocess; do
  read_source "$component"
  verify_snapshot
done
