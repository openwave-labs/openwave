#!/usr/bin/env bash
# Cut a release: bump the version on the main branch through a pull request of
# its own, then tag that commit and publish the GitHub release.
#
#   dev_docs/utils/new_release.sh              ask once, then do every step
#   dev_docs/utils/new_release.sh --dry-run    say what would be done, write nothing
#   dev_docs/utils/new_release.sh --yes        do not ask (for an unattended call)
#   dev_docs/utils/new_release.sh --draft      leave the release as a draft to publish on the web
#   dev_docs/utils/new_release.sh --no-sync    leave the checkout's own branch as it is at the end
#   dev_docs/utils/new_release.sh --selftest   run every step against a made repo in a temp folder
#
# The number is never typed. It is the highest v<YY>.<N> tag plus one, or
# <YY>.1 when the year has changed (dev_docs/VERSION_MANAGEMENT.md).
#
# What it does, in order:
#   1. reads the remote: the last tag, the version in the two files on the main
#      branch, and what was merged since the last tag
#   2. makes a single-use branch release-v<version> from the main branch, in a
#      temporary worktree, so the checkout it is called from is never touched
#      and nothing that waits on another branch rides along
#   3. edits `version` in pyproject.toml and `__version__` in
#      openwave/__init__.py, commits (signed off) and pushes that branch
#   4. opens the pull request and merges it with a merge commit
#   5. creates the tag v<version> and the release on that merge commit, with the
#      notes GitHub generates from the merged pull requests, marked as latest
#   6. deletes the single-use branch and the worktree, and fast-forwards the
#      checkout's own branch when it has nothing of its own ahead of main
#
# It can be called again after a step failed: each call reads from the remote
# what is already done (the branch pushed, the pull request open, the bump
# merged) and goes on from there.
#
# Needs git, perl and an authenticated gh, and the right to merge on the
# repository (the merge uses --admin, as a maintainer's own pull request does).
set -euo pipefail

REPO=${OPENWAVE_REPO:-openwave-labs/openwave}
REMOTE=origin
BASE=main
PYPROJECT=pyproject.toml
INIT=openwave/__init__.py

say() { printf 'new_release: %s\n' "$*"; }
die() { printf 'new_release: STOP: %s\n' "$*" >&2; exit 1; }

# The next version from the last one and the two-digit year of today.
next_version() {
    local last=$1 yy=$2 last_yy last_n
    case $last in
        [0-9][0-9].[1-9] | [0-9][0-9].[1-9][0-9] | [0-9][0-9].[1-9][0-9][0-9]) ;;
        *) return 1 ;;
    esac
    last_yy=${last%%.*}
    last_n=${last#*.}
    if [ "$((10#$yy))" -lt "$((10#$last_yy))" ]; then
        return 1
    elif [ "$((10#$yy))" -gt "$((10#$last_yy))" ]; then
        printf '%s.1\n' "$yy"
    else
        printf '%s.%s\n' "$last_yy" "$((last_n + 1))"
    fi
}

# The version a file states at a git reference: exactly one matching line, or nothing.
version_at() {
    local ref=$1 file=$2 pattern out
    case $file in
        "$PYPROJECT") pattern='s/^version = "\([^"]*\)"$/\1/p' ;;
        *) pattern='s/^__version__ = "\([^"]*\)"$/\1/p' ;;
    esac
    out=$(git show "$ref:$file" | sed -n "$pattern")
    [ "$(printf '%s\n' "$out" | wc -l | tr -d ' ')" = 1 ] || return 1
    [ -n "$out" ] || return 1
    printf '%s\n' "$out"
}

# Both files at a reference state the same version: print it, or stop.
synced_version_at() {
    local ref=$1 a b
    a=$(version_at "$ref" "$PYPROJECT") || die "$PYPROJECT at $ref has no single version line"
    b=$(version_at "$ref" "$INIT") || die "$INIT at $ref has no single __version__ line"
    [ "$a" = "$b" ] || die "the two files disagree at $ref: $PYPROJECT says $a, $INIT says $b"
    printf '%s\n' "$a"
}

# A reference holds the bump and nothing else, measured from where it left main.
verify_bump() {
    local ref=$1 want=$2 got stat expect
    got=$(synced_version_at "$ref")
    [ "$got" = "$want" ] || die "$ref states version $got, not $want"
    stat=$(git diff --numstat "$REMOTE/$BASE...$ref" | sort)
    expect=$(printf '1\t1\t%s\n1\t1\t%s\n' "$INIT" "$PYPROJECT" | sort)
    [ "$stat" = "$expect" ] || die "$ref changes more than the two version lines"
}

WORKTREE_PARENT=
BRANCH=
cleanup() {
    local code=$?
    trap - EXIT
    if [ -n "$WORKTREE_PARENT" ] && [ -d "$WORKTREE_PARENT" ]; then
        git worktree remove --force "$WORKTREE_PARENT/$BRANCH" >/dev/null 2>&1 || true
        rm -rf "$WORKTREE_PARENT"
        git worktree prune >/dev/null 2>&1 || true
    fi
    if [ -n "$BRANCH" ] && git show-ref --verify --quiet "refs/heads/$BRANCH"; then
        git branch -q -D "$BRANCH" >/dev/null 2>&1 || true
    fi
    if [ "$code" -ne 0 ]; then
        printf 'new_release: not finished. Read the STOP line above; a new call goes on from what the remote already holds.\n' >&2
    fi
    exit "$code"
}

remote_branch_exists() { git ls-remote --exit-code --heads "$REMOTE" "$1" >/dev/null 2>&1; }

# Wait until a command prints something other than the value to wait out.
poll() {
    local waitout=$1 out i
    shift
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        out=$("$@" 2>/dev/null || true)
        if [ -n "$out" ] && [ "$out" != "$waitout" ]; then
            printf '%s\n' "$out"
            return 0
        fi
        sleep 3
    done
    return 1
}

release() {
    local dry=0 yes=0 draft=0 sync=1 arg
    for arg in "$@"; do
        case $arg in
            --dry-run) dry=1 ;;
            --yes) yes=1 ;;
            --draft) draft=1 ;;
            --no-sync) sync=0 ;;
            *) die "unknown option $arg (see the head of this file)" ;;
        esac
    done

    command -v git >/dev/null 2>&1 || die "git is not installed"
    command -v gh >/dev/null 2>&1 || die "gh is not installed"
    command -v perl >/dev/null 2>&1 || die "perl is not installed"
    cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
    gh auth status >/dev/null 2>&1 || die "gh is not signed in (gh auth login)"
    if [ -z "${NEW_RELEASE_SELFTEST:-}" ]; then
        case $(git remote get-url "$REMOTE") in
            *"$REPO" | *"$REPO.git") ;;
            *) die "the remote $REMOTE is not $REPO" ;;
        esac
    fi

    # 1. Read the remote.
    git fetch -q --prune --tags "$REMOTE"
    local last_tag last next yy latest main_sha main_version commits pulls mode
    last_tag=$(git tag --list 'v*' --sort=-v:refname | { grep -E '^v[0-9]{2}\.[1-9][0-9]*$' || true; } | sed -n 1p)
    [ -n "$last_tag" ] || die "no v<YY>.<N> tag found"
    last=${last_tag#v}
    yy=$(date +%y)
    next=$(next_version "$last" "$yy") || die "cannot count on from $last_tag in year $yy"
    BRANCH=release-v$next
    latest=$(gh api "repos/$REPO/releases/latest" -q .tag_name 2>/dev/null || true)
    [ "$latest" = "$last_tag" ] || die "the highest tag is $last_tag but the latest release is ${latest:-none}: settle that first"
    git merge-base --is-ancestor "$last_tag" "$REMOTE/$BASE" || die "$last_tag is not on $BASE"
    if gh release view "v$next" -R "$REPO" >/dev/null 2>&1; then
        die "a release v$next exists already (a draft waiting to be published?)"
    fi
    main_sha=$(git rev-parse "$REMOTE/$BASE")
    main_version=$(synced_version_at "$REMOTE/$BASE")
    commits=$(git rev-list --count "$last_tag..$REMOTE/$BASE")
    pulls=$(git log --first-parent --merges --format=%s "$last_tag..$REMOTE/$BASE" | grep -c '^Merge pull request' || true)
    if [ "$main_version" = "$last" ]; then
        [ "$commits" -gt 0 ] || die "nothing was merged on $BASE since $last_tag"
        mode=bump
    elif [ "$main_version" = "$next" ]; then
        mode=release-only
    else
        die "$BASE states version $main_version; expected $last (to bump) or $next (bump merged)"
    fi

    say "release v$next (the last one is $last_tag)"
    say "$BASE is at ${main_sha:0:8}: $commits commits and $pulls merged pull requests since $last_tag"
    if [ "$mode" = bump ]; then
        say "steps: branch $BRANCH, pull request, merge, tag and release v$next"
    else
        say "the bump to $next is on $BASE already. Steps: tag and release v$next"
    fi
    [ "$draft" = 0 ] || say "the release is left as a draft"
    if [ "$dry" = 1 ]; then
        say "dry run: nothing was written"
        return 0
    fi
    if [ "$yes" = 0 ]; then
        [ -t 0 ] || die "no terminal to ask on: pass --yes"
        printf 'new_release: proceed? [y/N] '
        read -r arg
        case $arg in y | Y | yes) ;; *) die "not confirmed" ;; esac
    fi

    local target=$main_sha
    if [ "$mode" = bump ]; then
        # 2 and 3. The single-use branch, unless an earlier call pushed it.
        if remote_branch_exists "$BRANCH"; then
            git fetch -q "$REMOTE" "+refs/heads/$BRANCH:refs/remotes/$REMOTE/$BRANCH"
            verify_bump "$REMOTE/$BRANCH" "$next"
            say "the branch $BRANCH is on the remote already"
        else
            trap cleanup EXIT
            WORKTREE_PARENT=$(mktemp -d "${TMPDIR:-/tmp}/openwave-release.XXXXXX")
            git worktree prune
            git worktree add -q --no-track -B "$BRANCH" "$WORKTREE_PARENT/$BRANCH" "$REMOTE/$BASE"
            (
                cd "$WORKTREE_PARENT/$BRANCH"
                OLD=$last NEW=$next perl -pi -e 's/^version = "\Q$ENV{OLD}\E"$/version = "$ENV{NEW}"/' "$PYPROJECT"
                OLD=$last NEW=$next perl -pi -e 's/^__version__ = "\Q$ENV{OLD}\E"$/__version__ = "$ENV{NEW}"/' "$INIT"
                ! git diff --quiet -- "$PYPROJECT" "$INIT" || die "no version line reading $last was found to edit"
                git add "$PYPROJECT" "$INIT"
                git commit -q -s -m "Bump version to $next"
                verify_bump HEAD "$next"
                git push -q "$REMOTE" "$BRANCH"
            )
            say "pushed $BRANCH"
        fi

        # 4. The pull request and its merge.
        local pr state merged
        pr=$(gh pr list -R "$REPO" --head "$BRANCH" --state open --json number -q '.[0].number // empty')
        if [ -z "$pr" ]; then
            pr=$(gh pr create -R "$REPO" --base "$BASE" --head "$BRANCH" \
                --title "Bump version to $next" \
                --body "Version bump for release v$next: \`$PYPROJECT\` and \`$INIT\` go from $last to $next. Nothing else changes.")
            pr=${pr##*/}
        fi
        say "pull request #$pr"
        state=$(poll UNKNOWN gh pr view "$pr" -R "$REPO" --json mergeable -q .mergeable) || die "pull request #$pr: GitHub did not say whether it can merge"
        [ "$state" = MERGEABLE ] || die "pull request #$pr is $state"
        gh pr merge "$pr" -R "$REPO" --merge --admin >/dev/null
        merged=$(poll "OPEN " gh pr view "$pr" -R "$REPO" --json state,mergeCommit -q '.state + " " + (.mergeCommit.oid // "")') || die "pull request #$pr did not report its merge"
        [ "${merged%% *}" = MERGED ] || die "pull request #$pr is ${merged%% *}"
        target=${merged#* }
        [ -n "$target" ] || die "pull request #$pr reported no merge commit"
        git fetch -q "$REMOTE" "$BASE"
        git merge-base --is-ancestor "$target" "$REMOTE/$BASE" || die "the merge ${target:0:8} is not on $BASE"
        say "merged as ${target:0:8}"
    fi
    [ "$(synced_version_at "$target")" = "$next" ] || die "${target:0:8} does not state version $next"

    # 5. The tag and the release.
    if [ "$draft" = 1 ]; then
        gh release create "v$next" -R "$REPO" --target "$target" --title "Release v$next" \
            --generate-notes --notes-start-tag "$last_tag" --draft >/dev/null
    else
        gh release create "v$next" -R "$REPO" --target "$target" --title "Release v$next" \
            --generate-notes --notes-start-tag "$last_tag" --latest >/dev/null
        git fetch -q --tags "$REMOTE"
        [ "$(git rev-parse "v$next^{commit}")" = "$target" ] || die "the tag v$next is not on ${target:0:8}"
        latest=$(poll "$last_tag" gh api "repos/$REPO/releases/latest" -q .tag_name) || die "v$next is not shown as the latest release"
        [ "$latest" = "v$next" ] || die "the latest release is $latest, not v$next"
    fi

    # 6. Clean up, and bring the checkout's own branch level when it can be.
    if remote_branch_exists "$BRANCH"; then
        git push -q "$REMOTE" --delete "$BRANCH"
    fi
    git update-ref -d "refs/remotes/$REMOTE/$BRANCH" >/dev/null 2>&1 || true
    if [ "$sync" = 1 ]; then
        local cur
        cur=$(git symbolic-ref --short -q HEAD || true)
        if [ -z "$cur" ]; then
            say "the checkout is on no branch: left as it is"
        elif [ "$(git rev-parse HEAD)" = "$(git rev-parse "$REMOTE/$BASE")" ]; then
            :
        elif git merge-base --is-ancestor HEAD "$REMOTE/$BASE"; then
            if git merge -q --ff-only "$REMOTE/$BASE" 2>/dev/null; then
                say "$cur fast-forwarded to $BASE"
                if [ "$(git rev-parse --abbrev-ref -q "$cur@{upstream}" 2>/dev/null || true)" = "$REMOTE/$cur" ] && [ "$cur" != "$BASE" ]; then
                    git push -q "$REMOTE" "$cur"
                    say "$cur pushed"
                fi
            else
                say "$cur could not be fast-forwarded (local changes?): left as it is"
            fi
        else
            say "$cur has commits that are not on $BASE: left as it is, it meets $BASE at its own pull request"
        fi
    fi

    if [ "$draft" = 1 ]; then
        say "DRAFT v$next on ${target:0:8}: publish it on the web, the tag is made then"
    else
        say "DONE v$next on ${target:0:8}, latest"
    fi
    gh release view "v$next" -R "$REPO" --json url -q .url 2>/dev/null || true
}

# ---------------------------------------------------------------------------
# --selftest: every step against a made repository in a temp folder, with a
# stand-in for gh that keeps its pull request and its releases in that folder.
# Nothing outside the temp folder is read or written.
# ---------------------------------------------------------------------------

write_fake_gh() {
    cat >"$1" <<'FAKE'
#!/usr/bin/env bash
# Stand-in for gh, for new_release.sh --selftest only.
set -euo pipefail
S=$FAKE_GH_HOME
ORIGIN=$S/origin.git
json=
query=
for ((i = 1; i <= $#; i++)); do
    [ "${!i}" != --json ] || { j=$((i + 1)); json=${!j}; }
    [ "${!i}" != -q ] || { j=$((i + 1)); query=${!j}; }
done
arg_after() {
    local want=$1 k
    shift
    for ((k = 1; k <= $#; k++)); do
        if [ "${!k}" = "$want" ]; then k=$((k + 1)); printf '%s\n' "${!k}"; return 0; fi
    done
    return 1
}
fail_if() { if [ "${FAKE_GH_FAIL:-}" = "$1" ]; then echo "fake gh: made to fail at $1" >&2; exit 1; fi; }
case "$1 $2" in
    "auth status") ;;
    "api "*)
        [ -s "$S/latest" ] || exit 1
        cat "$S/latest"
        ;;
    "pr list")
        if [ "$(cat "$S/pr_state" 2>/dev/null)" = OPEN ] && [ "$(cat "$S/pr_head")" = "$(arg_after --head "$@")" ]; then echo 7; fi
        ;;
    "pr create")
        fail_if pr-create
        arg_after --head "$@" >"$S/pr_head"
        echo OPEN >"$S/pr_state"
        echo "https://example.invalid/pull/7"
        ;;
    "pr view")
        if [ "$json" = mergeable ]; then
            echo MERGEABLE
        else
            echo "$(cat "$S/pr_state") $(cat "$S/pr_sha" 2>/dev/null || true)"
        fi
        ;;
    "pr merge")
        fail_if pr-merge
        head=$(cat "$S/pr_head")
        rm -rf "$S/merger"
        git clone -q "$ORIGIN" "$S/merger"
        git -C "$S/merger" -c user.name=selftest -c user.email=selftest@example.invalid \
            merge -q --no-ff -m "Merge pull request #7 from selftest/$head" "origin/$head"
        git -C "$S/merger" push -q origin main
        git -C "$S/merger" rev-parse HEAD >"$S/pr_sha"
        echo MERGED >"$S/pr_state"
        ;;
    "release view")
        [ -e "$S/release_$3" ] || exit 1
        [ "$json" != url ] || echo "https://example.invalid/releases/$3"
        ;;
    "release create")
        fail_if release-create
        tag=$3
        target=$(arg_after --target "$@")
        arg_after --notes-start-tag "$@" >/dev/null
        case " $* " in *" --generate-notes "*) ;; *) echo "fake gh: no --generate-notes" >&2; exit 1 ;; esac
        case " $* " in
            *" --draft "*) echo draft >"$S/release_$tag" ;;
            *" --latest "*)
                git --git-dir "$ORIGIN" tag "$tag" "$target"
                echo published >"$S/release_$tag"
                echo "$tag" >"$S/latest"
                ;;
            *) echo "fake gh: neither --draft nor --latest" >&2; exit 1 ;;
        esac
        ;;
    *) echo "fake gh: unexpected call: $*" >&2; exit 1 ;;
esac
FAKE
    chmod +x "$1"
}

# A made origin and a working clone, with a last tag v<tag version> and one
# commit merged after it. Prints nothing; the sandbox is the folder $1.
make_sandbox() {
    local s=$1 tagged=$2 gi="git -c user.name=selftest -c user.email=selftest@example.invalid"
    mkdir -p "$s/bin"
    git init -q --bare -b main "$s/origin.git"
    git clone -q "$s/origin.git" "$s/work" 2>/dev/null
    (
        cd "$s/work"
        git config user.name selftest
        git config user.email selftest@example.invalid
        git checkout -q -b main 2>/dev/null || true
        mkdir -p openwave dev_docs/utils
        printf '[project]\nname = "X"\n# version = "0.0" in a comment is not the version line\nversion = "%s"\n' "$tagged" >"$PYPROJECT"
        printf '"""Doc."""\n\n__version__ = "%s"\n' "$tagged" >"$INIT"
        cp "$SELF" dev_docs/utils/new_release.sh
        $gi add -A
        $gi commit -q -m "Start"
        git push -q -u origin main
        git tag "v$tagged"
        git push -q origin "v$tagged"
        echo one >feature.txt
        $gi add feature.txt
        $gi commit -q -m "A change since the tag"
        git push -q origin main
    )
    echo "v$tagged" >"$s/latest"
    write_fake_gh "$s/bin/gh"
}

selftest() {
    local root yy prev s out fails=0 checks=0
    yy=$(date +%y)
    prev=$(printf '%02d' "$((10#$yy - 1))")
    root=$(mktemp -d "${TMPDIR:-/tmp}/openwave-release-selftest.XXXXXX")
    SELFTEST_ROOT=$root
    trap 'rm -rf "$SELFTEST_ROOT"' EXIT

    ok() {
        checks=$((checks + 1))
        if "$@" >/dev/null 2>&1; then printf 'PASS  %s\n' "$LABEL"; else printf 'FAIL  %s\n' "$LABEL"; fails=$((fails + 1)); fi
    }
    is() { [ "$1" = "$2" ]; }
    run() { (cd "$s/work" && PATH="$s/bin:$PATH" FAKE_GH_HOME=$s NEW_RELEASE_SELFTEST=1 bash dev_docs/utils/new_release.sh "$@"); }
    origin() { git --git-dir "$s/origin.git" "$@"; }

    # The count.
    LABEL="26.16 in year 26 gives 26.17"; ok is "$(next_version 26.16 26)" 26.17
    LABEL="26.9 in year 26 gives 26.10"; ok is "$(next_version 26.9 26)" 26.10
    LABEL="26.16 in year 27 gives 27.1"; ok is "$(next_version 26.16 27)" 27.1
    LABEL="27.1 in year 27 gives 27.2"; ok is "$(next_version 27.1 27)" 27.2
    LABEL="08 and 09 are read as numbers"; ok is "$(next_version 08.3 09)" 09.1
    LABEL="a tag from a later year is refused"; ok is "$(next_version 27.1 26 || echo refused)" refused
    LABEL="a zero-padded count is refused"; ok is "$(next_version 26.016 26 || echo refused)" refused
    LABEL="a three-part version is refused"; ok is "$(next_version 26.9.22 26 || echo refused)" refused

    # A. The whole path.
    s=$root/a
    make_sandbox "$s" "$yy.3"
    out=$(run --dry-run 2>&1) || true
    LABEL="A dry run names the next version"; ok grep -q "release v$yy.4 " <<<"$out"
    LABEL="A dry run writes nothing: no branch, no tag"; ok is "$(origin for-each-ref --format='%(refname)' | sort | tr '\n' ' ')" "refs/heads/main refs/tags/v$yy.3 "
    out=$(run 2>&1 </dev/null) && out="$out (returned 0)"
    LABEL="A without --yes and without a terminal it stops"; ok grep -q "pass --yes" <<<"$out"
    LABEL="A ... and returns an error"; ok is "$(grep -c 'returned 0' <<<"$out")" 0
    out=$(run --yes 2>&1) || out="$out (FAILED)"
    LABEL="A the full call ends with DONE"; ok grep -q "DONE v$yy.4 " <<<"$out"
    LABEL="A main states the new version in pyproject.toml"; ok is "$(origin show "main:$PYPROJECT" | grep -c "^version = \"$yy.4\"$")" 1
    LABEL="A main states the new version in __init__.py"; ok is "$(origin show "main:$INIT" | grep -c "^__version__ = \"$yy.4\"$")" 1
    LABEL="A the head of main is a merge commit"; ok is "$(origin rev-list --parents -n 1 main | wc -w | tr -d ' ')" 3
    LABEL="A the bump commit is signed off and has a one-line subject"; ok is "$(origin log -1 --format='%s|%(trailers:key=Signed-off-by,valueonly)' main^2 | tr -d '\n')" "Bump version to $yy.4|selftest <selftest@example.invalid>"
    LABEL="A the bump changes two lines in two files"; ok is "$(origin diff --shortstat main^1 main | tr -s ' ')" " 2 files changed, 2 insertions(+), 2 deletions(-)"
    LABEL="A the tag sits on the head of main"; ok is "$(origin rev-parse "v$yy.4")" "$(origin rev-parse main)"
    LABEL="A the single-use branch is gone from the remote"; ok is "$(origin for-each-ref refs/heads | wc -l | tr -d ' ')" 1
    LABEL="A no worktree is left"; ok is "$(git -C "$s/work" worktree list | wc -l | tr -d ' ')" 1
    LABEL="A no local branch is left"; ok is "$(git -C "$s/work" for-each-ref --format='%(refname:short)' refs/heads | tr '\n' ' ')" "main "
    LABEL="A no remote-tracking ref of the branch is left"; ok is "$(git -C "$s/work" for-each-ref refs/remotes | grep -c release-v || true)" 0
    LABEL="A the checkout was fast-forwarded to main"; ok is "$(git -C "$s/work" rev-parse HEAD)" "$(origin rev-parse main)"
    out=$(run --yes 2>&1) && out="$out (returned 0)"
    LABEL="A a second call finds nothing merged and stops"; ok grep -q "nothing was merged" <<<"$out"
    LABEL="A ... and returns an error"; ok is "$(grep -c 'returned 0' <<<"$out")" 0

    # B. A call that fails at the merge, then a call that goes on.
    s=$root/b
    make_sandbox "$s" "$yy.3"
    (cd "$s/work" && git -c user.name=selftest -c user.email=selftest@example.invalid commit -q --allow-empty -m "Local work that waits")
    out=$(FAKE_GH_FAIL=pr-merge run --yes 2>&1) && out="$out (returned 0)"
    LABEL="B a failed merge returns an error"; ok is "$(grep -c 'returned 0' <<<"$out")" 0
    LABEL="B ... with the branch left on the remote"; ok is "$(origin for-each-ref refs/heads | wc -l | tr -d ' ')" 2
    LABEL="B ... and no tag made"; ok is "$(origin for-each-ref refs/tags | wc -l | tr -d ' ')" 1
    LABEL="B ... and no worktree left"; ok is "$(git -C "$s/work" worktree list | wc -l | tr -d ' ')" 1
    out=$(run --yes 2>&1) || out="$out (FAILED)"
    LABEL="B the next call finds the branch and ends with DONE"; ok grep -q "on the remote already" <<<"$out"
    LABEL="B ... DONE"; ok grep -q "DONE v$yy.4 " <<<"$out"
    LABEL="B one bump commit only"; ok is "$(origin log --format=%s "v$yy.3..main" | grep -c '^Bump version')" 1
    LABEL="B the checkout's own commit was left alone"; ok grep -q "left as it is" <<<"$out"
    LABEL="B ... and is still its head"; ok is "$(git -C "$s/work" log -1 --format=%s)" "Local work that waits"

    # C. A call that fails at the release, then a call that only releases.
    s=$root/c
    make_sandbox "$s" "$yy.3"
    out=$(FAKE_GH_FAIL=release-create run --yes 2>&1) && out="$out (returned 0)"
    LABEL="C a failed release returns an error"; ok is "$(grep -c 'returned 0' <<<"$out")" 0
    LABEL="C ... with the bump merged"; ok is "$(origin show "main:$PYPROJECT" | grep -c "^version = \"$yy.4\"$")" 1
    out=$(run --yes 2>&1) || out="$out (FAILED)"
    LABEL="C the next call only tags and releases"; ok grep -q "on $BASE already" <<<"$out"
    LABEL="C ... DONE"; ok grep -q "DONE v$yy.4 " <<<"$out"
    LABEL="C the tag sits on the head of main"; ok is "$(origin rev-parse "v$yy.4")" "$(origin rev-parse main)"
    LABEL="C the leftover branch is gone"; ok is "$(origin for-each-ref refs/heads | wc -l | tr -d ' ')" 1
    LABEL="C one bump commit only"; ok is "$(origin log --format=%s "v$yy.3..main" | grep -c '^Bump version')" 1

    # D. The first release of a year, and a draft.
    s=$root/d
    make_sandbox "$s" "$prev.16"
    out=$(run --yes --draft 2>&1) || out="$out (FAILED)"
    LABEL="D after a tag of last year the next is $yy.1"; ok grep -q "DRAFT v$yy.1 " <<<"$out"
    LABEL="D a draft makes no tag"; ok is "$(origin for-each-ref refs/tags | wc -l | tr -d ' ')" 1
    out=$(run --yes 2>&1) && out="$out (returned 0)"
    LABEL="D a call while the draft waits stops"; ok grep -q "exists already" <<<"$out"

    # E. Guards.
    s=$root/e
    make_sandbox "$s" "$yy.3"
    (cd "$s/work" && printf '"""Doc."""\n\n__version__ = "%s.2"\n' "$yy" >"$INIT" &&
        git -c user.name=selftest -c user.email=selftest@example.invalid commit -q -am "Out of step" && git push -q origin main)
    out=$(run --yes 2>&1) && out="$out (returned 0)"
    LABEL="E two files that disagree stop the call"; ok grep -q "the two files disagree" <<<"$out"
    LABEL="E ... before anything is written"; ok is "$(origin for-each-ref | wc -l | tr -d ' ')" 2
    s=$root/f
    make_sandbox "$s" "$yy.3"
    echo "v$yy.2" >"$s/latest"
    out=$(run --yes 2>&1) && out="$out (returned 0)"
    LABEL="E a latest release that is not the highest tag stops the call"; ok grep -q "settle that first" <<<"$out"
    out=$(run --bogus 2>&1) && out="$out (returned 0)"
    LABEL="E an unknown option stops the call"; ok grep -q "unknown option" <<<"$out"

    printf '%s checks, %s failed\n' "$checks" "$fails"
    [ "$fails" = 0 ]
}

SELF=$(cd "$(dirname "$0")" && pwd -P)/$(basename "$0")
if [ "${1:-}" = --selftest ]; then
    selftest
elif [ "${1:-}" = -h ] || [ "${1:-}" = --help ]; then
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
else
    release "$@"
fi
