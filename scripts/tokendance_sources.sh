#!/usr/bin/env bash
set -euo pipefail
umask 077

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ $# == 1 && "$1" == verify ]]; then
    mode=verify
elif [[ $# == 2 && "$1" == stage && -n "$2" ]]; then
    mode=stage
else
    printf 'Usage: %s verify | stage PATH\n' "$0" >&2
    exit 2
fi

unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY \
    GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_NAMESPACE GIT_SHALLOW_FILE GIT_CONFIG_PARAMETERS
export GIT_CONFIG_COUNT=0 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export GIT_ALLOW_PROTOCOL= GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1
export GIT_OPTIONAL_LOCKS=0 GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1
export LC_ALL=C

local_git() {
    git -c core.hooksPath=/dev/null -c core.fsmonitor=false -c core.autocrlf=false "$@"
}

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
pins="$project/third_party/upstream/sources.tsv"
[[ "$(local_git -C "$project" rev-parse --show-toplevel)" == "$project" ]] ||
    die "Run this script from an EvidenceStore checkout."
local_git -C "$project" diff --quiet HEAD -- third_party/checkouts third_party/upstream ||
    die "The tracked vendor snapshots or upstream pins have local changes."
[[ "$(local_git -C "$project" ls-tree --name-only HEAD:third_party/checkouts)" == $'knlp\nlmcache\nvllm' ]] ||
    die "Expected exactly knlp, vllm, and lmcache under third_party/checkouts."
awk -F '\t' '
    NF != 3 || $1 !~ /^(knlp|vllm|lmcache)$/ || seen[$1]++ ||
    length($2) != 40 || $2 !~ /^[0-9a-f]+$/ ||
    length($3) != 40 || $3 !~ /^[0-9a-f]+$/ { invalid = 1 }
    END { exit (invalid || NR != 3) }
' "$pins" || die "Expected one tab-separated name, commit, and tree row per component in $pins."

read_pin() {
    name="$1"
    read -r commit tree <<< "$(awk -F '\t' -v name="$name" '$1 == name { print $2, $3 }' "$pins")"
    [[ "$commit" =~ ^[0-9a-f]{40}$ && "$tree" =~ ^[0-9a-f]{40}$ ]] ||
        die "Invalid commit or tree in the $name pin."
    payload="$project/third_party/upstream/$name.commit"
    [[ -f "$payload" && ! -L "$payload" ]] || die "Missing $name commit payload."
    shallow=false
    if awk '/^$/ { exit } /^parent / { found = 1 } END { exit !found }' "$payload"; then
        shallow=true
    fi
}

verify_pin() {
    [[ "$(local_git -C "$project" hash-object -t commit -- "$payload")" == "$commit" &&
       "$(head -n 1 "$payload")" == "tree $tree" ]] ||
        die "$name commit payload does not match its pin."
    [[ "$(local_git -C "$project" rev-parse "HEAD:third_party/checkouts/$name")" == "$tree" &&
       "$(local_git -C "$project" cat-file -t "$tree")" == tree ]] ||
        die "$name vendor snapshot does not match its pinned tree."
    if ! local_git -C "$project" ls-tree -r "$tree" | awk '$1 == "160000" { found = 1 } END { exit found }'; then
        die "$name vendor snapshot contains a Git link or could not be enumerated."
    fi
    printf '%s source verified %s %s\n' "$name" "$commit" "$tree"
}

for component in knlp vllm lmcache; do
    read_pin "$component"
    verify_pin
done

[[ "$mode" == stage ]] || exit 0

stage_path="$2"
[[ "$stage_path" == /* ]] || stage_path="$PWD/$stage_path"
while [[ "$stage_path" == */ && "$stage_path" != / ]]; do
    stage_path="${stage_path%/}"
done
[[ ! -L "$stage_path" ]] || die "The stage directory must not be a symlink."
ancestor="$stage_path"
suffix=
while [[ ! -d "$ancestor" ]]; do
    [[ ! -e "$ancestor" && ! -L "$ancestor" ]] ||
        die "The stage directory has a non-directory ancestor at $ancestor."
    leaf="${ancestor##*/}"
    [[ -n "$leaf" && "$leaf" != . && "$leaf" != .. ]] ||
        die "Use a stage path without unresolved dot segments."
    suffix="/$leaf$suffix"
    ancestor="${ancestor%/*}"
    ancestor="${ancestor:-/}"
done
stage="$(cd -- "$ancestor" && pwd -P)"
stage="${stage%/}$suffix"
case "$stage" in
    ''|"$project"|"$project"/*|*/.git|*/.git/*)
        die "Choose a stage directory outside the EvidenceStore checkout and Git metadata."
        ;;
esac

mkdir -p -- "$stage"
lock="$stage/.tokendance-stage.lock"
mkdir -- "$lock" ||
    die "The stage directory is locked. Wait for the other stage command or choose a fresh path."
temporary=
cleanup() {
    if [[ -n "$temporary" ]]; then rm -rf -- "$temporary"; fi
    rmdir -- "$lock"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

project_objects="$(local_git -C "$project" rev-parse --path-format=absolute --git-path objects)"
[[ "$project_objects" == /* && "$project_objects" != *$'\n'* && -d "$project_objects" ]] ||
    die "Cannot resolve the EvidenceStore Git object directory."

verify_child() {
    local checkout="$1" metadata="$1/.git" file state remotes foreign
    [[ -d "$checkout" && ! -L "$checkout" && -d "$metadata" && ! -L "$metadata" &&
       -d "$metadata/objects" && ! -L "$metadata/objects" ]] ||
        die "Expected an independent Git checkout at $checkout."
    for file in commondir objects/info/alternates objects/info/http-alternates; do
        [[ ! -e "$metadata/$file" && ! -L "$metadata/$file" ]] ||
            die "$checkout uses a separate Git object store."
    done
    foreign="$(find "$metadata/objects" \( -type l -o -name '*.promisor' \) -print -quit)"
    [[ -z "$foreign" ]] ||
        die "$checkout has linked or externally promised Git objects."
    [[ "$(local_git -C "$checkout" rev-parse HEAD)" == "$commit" &&
       "$(local_git -C "$checkout" rev-parse 'HEAD^{tree}')" == "$tree" ]] ||
        die "$checkout does not match the pinned $name commit and tree."
    if local_git -C "$checkout" symbolic-ref --quiet HEAD >/dev/null; then
        die "$checkout must have a detached HEAD."
    else
        [[ "$?" == 1 ]] || die "Could not read the branch state of $checkout."
    fi
    remotes="$(local_git -C "$checkout" remote)"
    [[ -z "$remotes" ]] ||
        die "$checkout has a configured remote."
    if "$shallow"; then
        [[ -f "$metadata/shallow" && ! -L "$metadata/shallow" &&
           "$(<"$metadata/shallow")" == "$commit" ]] ||
            die "$checkout is missing the shallow boundary at its pinned commit."
    else
        [[ ! -e "$metadata/shallow" && ! -L "$metadata/shallow" ]] ||
            die "$checkout has an unexpected shallow boundary."
    fi
    state="$(local_git -C "$checkout" status --porcelain=v1 --untracked-files=normal)"
    [[ -z "$state" ]] ||
        die "$checkout has tracked changes or unexpected untracked files."
    local_git -C "$checkout" fsck --connectivity-only --no-reflogs --no-dangling HEAD ||
        die "$checkout is missing required Git objects."
}

for component in knlp vllm lmcache; do
    read_pin "$component"
    destination="$stage/$component"
    if [[ -e "$destination" || -L "$destination" ]]; then
        verify_child "$destination"
    else
        if [[ -z "$temporary" ]]; then
            temporary="$(mktemp -d "$stage/.tokendance-stage.XXXXXX")"
        fi
        staged="$temporary/$component"
        local_git init --quiet --template= --object-format=sha1 "$staged"
        printf '%s\n' "$project_objects" > "$staged/.git/objects/info/alternates"
        [[ "$(local_git -C "$staged" hash-object -w -t commit -- "$payload")" == "$commit" ]] ||
            die "Could not import the pinned $name commit."
        if "$shallow"; then
            printf '%s\n' "$commit" > "$staged/.git/shallow"
        fi
        local_git -C "$staged" update-ref --no-deref HEAD "$commit"
        local_git -C "$staged" repack -a -d --quiet
        rm -- "$staged/.git/objects/info/alternates"
        local_git -C "$staged" reset --hard --quiet HEAD
        verify_child "$staged"
        mv -- "$staged" "$destination"
    fi
    printf '%s staged at %s\n' "$name" "$destination"
done
