#!/usr/bin/env bash
set -euo pipefail
umask 077

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
provenance="$project/third_party/upstream"

read_source() {
  local component="$1"
  case "$component" in
    vllm|lmcache) ;;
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

verify_build() {
  local build="$1"
  if [[ "$(git -C "$build" rev-parse --show-toplevel)" != "$build" ||
        "$(git -C "$build" rev-parse HEAD)" != "$pin" ||
        "$(git -C "$build" rev-parse 'HEAD^{tree}')" != "$tree" ||
        -n "$(git -C "$build" remote)" ]] ||
     git -C "$build" symbolic-ref -q HEAD >/dev/null; then
    printf 'Detached build checkout verification failed for %s\n' "$build" >&2
    return 1
  fi
  git -C "$build" diff --exit-code HEAD --
}

case "$#:${1:-}" in
  1:verify)
    for component in vllm lmcache; do
      read_source "$component"
      verify_snapshot
    done
    ;;
  3:materialize|3:check-build)
    read_source "$2"
    build="$(cd "$(dirname "$3")" && pwd -P)/$(basename "$3")"
    if [[ "$1" == materialize && ! -e "$build" ]]; then
      verify_snapshot
      stage="$(mktemp -d "$(dirname "$build")/.${2}-source.XXXXXX")"
      trap 'rm -rf -- "$stage"' EXIT
      git -C "$project" archive "HEAD:$source_path" | tar -xf - -C "$stage"
      git init --quiet --template= "$stage"
      git -C "$stage" config core.autocrlf false
      git -C "$stage" add --all --force
      test "$(git -C "$stage" write-tree)" = "$tree"
      test "$(git -C "$stage" hash-object -w -t commit "$commit_file")" = "$pin"
      # A single-commit shallow boundary keeps Git from looking for upstream history.
      printf '%s\n' "$pin" > "$stage/.git/shallow"
      git -C "$stage" checkout --quiet --detach "$pin"
      verify_build "$stage"
      mv -T -- "$stage" "$build"
    fi
    verify_build "$build"
    ;;
  *)
    printf 'Usage: %s verify | materialize COMPONENT DIRECTORY | check-build COMPONENT DIRECTORY\n' "$0" >&2
    exit 2
    ;;
esac
