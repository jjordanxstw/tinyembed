# Contributing

This is a solo project, but it follows the same workflow a team would. The
rules below keep the history easy to read and `main` always releasable.

## Workflow

1. **Open an issue** that describes the change.
2. **Create a branch from `main`** with a prefix that matches the change:

   | Prefix | Use for |
   |---|---|
   | `feat/` | New behaviour |
   | `fix/` | Bug fixes |
   | `refactor/` | Code changes that do not change behaviour |
   | `perf/` | Performance improvements |
   | `test/` | Test-only changes |
   | `docs/` | Documentation |
   | `build/` | Build system, dependencies and tooling |
   | `ci/` | CI workflows |
   | `chore/` | Repository housekeeping |

   Example: `feat/weight-loader`
3. **Commit in small, focused steps** (see [Commit messages](#commit-messages)).
4. **Rebase on the latest `main`** before opening a pull request:

   ```bash
   git fetch origin
   git rebase origin/main
   ```

5. **Open a pull request** and fill in the template. CI must pass.
6. **Merge with a merge commit** (`git merge --no-ff`, or "Create a merge
   commit" on GitHub). The branch was rebased first, so the history stays
   linear except for one merge commit per branch. Each change can be read,
   and reverted, as one unit.
7. **Delete the branch** after it is merged.

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional scope>): <summary in the imperative mood, lower case, no period>
```

- **Types:** `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `build`,
  `ci`, `chore`
- **Scopes used in this repository:** `core` (the library), `cli`, `bench`, `tools`, `cmake`,
  `examples`, `github`
- Keep the summary under 72 characters. Use the body to explain *why* when it
  is not obvious.
- **Code and its tests go in separate commits:** first the `feat` or `fix`
  commit, then a `test` commit with the same scope.

Examples:

```text
feat(core): memory-map weight files and validate the header
test(core): reject weight files with bad offsets
perf(core): add AVX2 kernel for matrix multiply
```

## Before you push

```bash
cmake --preset dev && cmake --build --preset dev && ctest --preset dev
cmake --preset asan && cmake --build --preset asan && ctest --preset asan
git ls-files '*.c' '*.h' | xargs clang-format --dry-run --Werror

# Python tools: lint, format and tests
uv run --project tools ruff check tools
uv run --project tools ruff format --check tools
uv run --project tools pytest tools
```

Some tools tests run the C programs. Point them at a build with
`TINYEMBED_CLI=build/dev/bin/tinyembed-cli` and
`TINYEMBED_MAKE_FIXTURE=build/dev/bin/make_fixture`; without these variables
they are skipped.

Generated files are committed and must be regenerated, not edited:
`src/unicode_data.c` (`tools/gen_unicode_data.py`),
`tests/data/tokenizer_cases.tsv` (`tools/make_tokenizer_cases.py`, after
changing `tests/data/tokenizer_corpus.txt`) and
`tests/data/forward_reference.txt` (`tools/make_reference.py`). The last two
need the `reference` dependency group (transformers and PyTorch):

```bash
uv run --project tools --group reference tools/make_reference.py
```

The tests that need the exported model run when it is at
`models/multilingual-e5-small.temb`.

## Definition of done

- [ ] Tests cover the change, in their own `test:` commit
- [ ] Lint, type checks and tests pass locally and in CI
- [ ] Docs are updated if behaviour or setup changed (README, `docs/`, ADRs)
- [ ] `CHANGELOG.md` is updated under **Unreleased**

## Versioning

The project uses [Semantic Versioning](https://semver.org/) and records
changes in [CHANGELOG.md](CHANGELOG.md), following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
