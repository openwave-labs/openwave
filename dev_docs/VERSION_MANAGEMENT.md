# Version Management

## Overview

OpenWave uses a **single source of truth** approach for version management that works correctly with both regular installations and editable (development) installations.

## How It Works

### Version Definition

The version is defined in two places:

1. **Source code**: `openwave/__init__.py` contains `__version__ = "X.Y.Z"`
2. **Build metadata**: `pyproject.toml` contains `version = "X.Y.Z"`

Both files should always have the **same version number**.

### Version Access

The codebase accesses the version from the source code directly:

```python
from openwave import __version__
```

This approach ensures:

- Developers with editable installs (`pip install -e .`) see the current version immediately
- No need to reinstall after version bumps
- Works correctly with both development and production installations
- Fallback to metadata if `__version__` is not available

## For Developers

### Updating the Version

When bumping the version, update **both** files:

1. Edit `openwave/__init__.py`:

   ```python
   __version__ = "26.12"  # The previous release plus one
   ```

1. Edit `pyproject.toml`:

   ```toml
   version = "26.12"  # Update this to match
   ```

### Why This Works with Editable Installs

- **Editable install** (`pip install -e .`): Python imports directly from your source directory, so changes to `__init__.py` are immediately visible
- **Regular install** (`pip install .`): The version in `__init__.py` is copied during installation, and the metadata is generated from `pyproject.toml`

Both installation methods will see the same version number.

## Version Numbering

OpenWave uses **calendar versioning (CalVer)** in the form `YY.N`: the year the release was cut,
then the release count in that year. `26.11` is the eleventh-numbered release of 2026, and the
first release of 2027 is `27.1`: the count restarts each January. This is the scheme pip uses
(`24.0`, `24.1`, ..., `25.0`). Adopted 2026-10-05, replacing `YY.M.D` (the release date), which
had replaced SemVer at `1.6.10` on 2026-09-07.

### Why not SemVer

A SemVer number is a backward-compatibility promise addressed to a dependency resolver. This
project has no resolver to make one to: it is not published to PyPI, nothing pins a version
range against it, and with no CI there is nothing that could check such a promise even in
principle. `MINOR` versus `PATCH` was a judgment call made on every release for no reader.

### Why `YY.N` replaced `YY.M.D`

The date form needed a fourth component (`26.9.7.1`) for a second release on the same day, and a
letter there (`26.9.7b`) would have been read by PEP 440 as a beta of a release that already
shipped. A count has no same-day case: every release is the previous one plus one.

The tradeoff, stated plainly: the number no longer carries the day. The year still tells a reader
of a dated finding, method note or run record roughly where the engine stood, and the exact date
is the date of the `v<version>` git tag and its GitHub release. CalVer still says nothing about
compatibility, which was never verified anyway.

### Rules

| Rule | Reason |
| --- | --- |
| Each release is the previous one plus one: `26.11`, `26.12`, `26.13` | No judgment call, and no same-day collision |
| The first release of a new year is `YY.1`: `27.1` | The year in front would mean nothing if the count ran on forever (`27.143` would look like 143 releases in 2027) |
| No zero padding: `26.11`, never `26.011` | PEP 440 strips leading zeros, so the padded form installs as `26.11` and stops matching its own tag |
| No `v` in `__init__.py` or `pyproject.toml` | PEP 440 strips it too. The `v` prefix belongs on the git tag alone, which is where the existing convention already puts it |
| No letter suffix | ⚠️ PEP 440 reads `26.11b` as a **beta** of `26.11`, which sorts BEFORE it and which `pip install` skips by default |
| The count is releases (tags), not commits | Work between releases keeps the last released version |

### Ordering

`YY.N` sorts correctly under PEP 440 because each component is compared as an integer, not as
text: `26.9 < 26.11 < 26.100 < 27.1`. Each switch moved forward, never back: `1.6.10 < 26.9.7`,
and the first `YY.N`, `26.11`, is greater than every `26.10.x` and than the last dated release,
`26.9.22` (11 > 9 and 11 > 10 in the second component). Returning to either earlier scheme would
require a version decrease, which no installer would select.

## Implementation Details

### Files Using Version

The following files display the version to users:

- `openwave/i_o/cli.py`: CLI menu headers (lines 159-164, 223-229)
- `openwave/i_o/render.py`: Window title (lines 20-29)

All files use the same pattern:

```python
try:
    from openwave import __version__
    pkg_version = __version__
except ImportError:
    # Fallback to metadata if __version__ not available
    from importlib.metadata import version
    pkg_version = version("OPENWAVE")
```

### Why Not Use `importlib.metadata.version()` Only?

The `importlib.metadata.version()` function reads from package metadata installed by pip. This metadata is only updated when you reinstall the package:

- With editable installs, metadata is created once during `pip install -e .`
- Subsequent code changes (including version bumps) don't update the metadata
- Developers would need to run `pip install -e .` after every version bump

By reading from `__version__` in the source code, we avoid this issue entirely.

## Alternative Approaches

### setuptools-scm (Not Used)

An alternative approach is to use `setuptools-scm` to derive versions from git tags. We chose not to use this because:

- Adds complexity and dependencies
- Requires proper git tagging discipline
- Can be confusing when working with uncommitted changes
- Simple dual-file approach is more transparent and explicit

## Cutting a Release

A release is one command, run from any checkout of the repository, on any branch:

```bash
dev_docs/utils/new_release.sh --dry-run   # says what would be released, writes nothing
dev_docs/utils/new_release.sh             # asks once, then does every step
```

[`utils/new_release.sh`](utils/new_release.sh) never takes a number: it reads the highest
`v<YY>.<N>` tag and counts on from it (§ Which Number to Use).

| Step | What The Script Does |
| --- | --- |
| 1. Read | Fetches the remote, then reads the last tag, the version the two files state on `main`, and what was merged since the last tag. It stops when the two files disagree, when nothing was merged, or when the highest tag is not the latest release |
| 2. Branch | Makes a single-use branch `release-v<version>` from `main` in a temporary worktree. The checkout it was called from is not touched, and nothing that waits on another branch rides along |
| 3. Bump | Edits `version` in `pyproject.toml` and `__version__` in `openwave/__init__.py`, commits (signed off, `Bump version to <version>`) and pushes that branch. The commit hook runs as on any commit |
| 4. Merge | Opens the pull request, which changes those two lines and nothing else, and merges it with a merge commit |
| 5. Release | Creates the tag `v<version>` and the release `Release v<version>` on that merge commit, with the notes GitHub generates from the merged pull requests, marked as latest. It then checks that the tag sits on the commit that states the version |
| 6. Clean Up | Deletes the single-use branch and the worktree. The branch of the checkout is fast-forwarded to `main` when it has no commit of its own ahead of it, and is left alone otherwise |

| Option | Effect |
| --- | --- |
| `--dry-run` | Step 1 only: the next version and what it would hold |
| `--yes` | No question before step 2, for an unattended call |
| `--draft` | The release is left as a draft, to read and publish on the web. GitHub makes the tag when the draft is published |
| `--no-sync` | Step 6 leaves the branch of the checkout as it is |
| `--selftest` | Runs every step, a failed merge, a failed release, the first release of a year and the guards against a made repository in a temp folder, with a stand-in for `gh`. Nothing outside that folder is read or written |

The script can be called again after a step failed. Each call reads from the remote what is done
already (the branch pushed, the pull request open, the bump merged) and goes on from there, so a
second call never makes a second bump.

It needs `git`, `perl` and a signed-in `gh`, and the right to merge on the repository: the merge
uses `--admin`, as a maintainer's own pull request does.

## When to Bump Version

### Recommended Workflow: Bump BEFORE Creating Tag/Release

The best practice is to bump the version **before** creating git tags and GitHub releases:

1. **Update the version** in your source code (`__init__.py` and `pyproject.toml`)
1. **Commit the version bump** with a clear message
1. **Create a git tag** matching that version
1. **Create a GitHub release** from that tag
1. **Publish to PyPI** (if applicable) using that tagged version

#### Why This Order?

This ensures:

- The tag points to code that actually contains that version number
- Users installing from that tag get the correct version
- Clear history: `git log` shows when each version was created
- The git tag and the package version are synchronized

#### The Same Steps By Hand

What the script does, as commands, for a release made without it:

```bash
# 1. The number: the previous release plus one, or YY.1 for the first release of a year
git fetch origin --tags
git tag --list 'v*' --sort=-v:refname | head -1   # the previous release, e.g. v26.11

# 2. A branch of its own from main, holding only the bump
git switch -c release-v26.12 origin/main
# Edit: openwave/__init__.py → __version__ = "26.12"
# Edit: pyproject.toml → version = "26.12"
git add openwave/__init__.py pyproject.toml
git commit -s -m "Bump version to 26.12"
git push origin release-v26.12

# 3. The pull request, merged with a merge commit
gh pr create --base main --head release-v26.12 --title "Bump version to 26.12" \
    --body "Version bump for release v26.12."
gh pr merge release-v26.12 --merge

# 4. The tag and the release on main, with the generated notes
gh release create v26.12 --target main --title "Release v26.12" --generate-notes --latest

# 5. (Optional) Publish to PyPI
python -m build
python -m twine upload dist/*
```

#### Alternative: Separate Version Bump Commit

Some teams prefer a dedicated "version bump" commit at the end of a release cycle:

```bash
# After all feature work is done:
git commit -m "Implement feature X"
git commit -m "Fix bug Y"
git commit -m "Update docs"

# Then bump version as last commit before tag
# Edit version files to the next number...
git commit -m "Bump version to 26.12"
git tag -a v26.12 -m "Release v26.12"
```

### What NOT to Do

- **Don't bump version AFTER creating the tag**: The tag would point to old version number
- **Don't commit version bumps on every commit**: Creates noise in git history
- **Don't leave version bumps uncommitted**: Other developers won't see the new version

### Which Number to Use

The previous release plus one, read from the tags:

```bash
git tag --list 'v*' --sort=-v:refname | head -1   # v26.11, so the next is 26.12
```

The only other case is the first release of a year: `YY.1` (`27.1`), whatever the last count of
the year before was.

### Pre-release Versions

⚠️ SemVer-style suffixes such as `0.2.0-dev` or `0.2.0-alpha.1` are NOT canonical PEP 440 and
silently mutate on install. Python rewrites them:

| Written | What pip records |
| --- | --- |
| `26.12-dev` | `26.12.dev0` |
| `26.12-alpha.1` | `26.12a1` |
| `26.12-beta.1` | `26.12b1` |
| `26.12-rc.1` | `26.12rc1` |

Write the canonical form directly if a pre-release is ever needed:

```python
__version__ = "26.12.dev0"   # Development (ongoing work)
__version__ = "26.12a1"      # Alpha (early testing)
__version__ = "26.12b1"      # Beta (feature complete)
__version__ = "26.12rc1"     # Release candidate (final testing)
__version__ = "26.12"        # Final release
```

⚠️ All four sort BEFORE `26.12`, and `pip install` skips them unless asked for with
`--pre`. That is what they are for. It is also why a hotfix must never be numbered `26.12b`:
it would be treated as a beta of a release that already shipped. A hotfix is simply the next number.

In practice a counted scheme has little use for these. The working version between releases
is simply the last released version until the day a new one is cut.

### Automation Options

The number is a count, so no version-bumping tool maps onto it: `bumpver update --patch` style
commands have nothing to bump. What is automated is the release as a whole, by
[`utils/new_release.sh`](utils/new_release.sh) (§ Cutting a Release), which reads the number from
the tags, checks that the two files agree, and checks that the tag sits on the commit that states
the version. To check the two files alone:

```bash
# Verify the two version strings are in sync
python -c "import tomllib,re,sys; \
t=tomllib.load(open('pyproject.toml','rb'))['project']['version']; \
i=re.search(r'__version__ = \"([^\"]+)\"',open('openwave/__init__.py').read()).group(1); \
sys.exit(0 if t==i else f'version mismatch: pyproject {t} vs __init__ {i}')"
```

## Best Practices Summary

1. Always update both `__init__.py` and `pyproject.toml` together
1. Bump version BEFORE creating git tags and releases
1. Use the pattern shown above when accessing version in code
1. Keep version numbers synchronized between source and build config
1. Use `YY.N`, the previous release plus one (`YY.1` in a new year), with no zero padding and no `v` prefix in the files
1. Create dedicated version bump commits, in a pull request of their own
1. Cut the release with `dev_docs/utils/new_release.sh`, which does all of the above
1. Document version changes in commit messages and release notes
