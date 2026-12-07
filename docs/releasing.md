# Releasing

A release is a version tag. The `Release` workflow builds the archives and
creates the GitHub release; nothing else is published.

## What a release contains

For each platform, a static and a shared build of the library:

| Platform | Archive |
|---|---|
| Linux x86-64 (glibc 2.35 or newer) | `tinyembed-X.Y.Z-linux-x86_64-{static,shared}.tar.gz` |
| Linux ARM64 (glibc 2.35 or newer) | `tinyembed-X.Y.Z-linux-aarch64-{static,shared}.tar.gz` |
| macOS ARM64 | `tinyembed-X.Y.Z-macos-arm64-{static,shared}.tar.gz` |
| Windows x64 (MSVC) | `tinyembed-X.Y.Z-windows-x64-{static,shared}.zip` |

Each archive is an installation prefix: `include/` with the headers,
`lib/` (and `bin/` for the Windows DLL) with the library,
`bin/tinyembed-cli`, `lib/cmake/tinyembed/` for `find_package(tinyembed)`
and `lib/pkgconfig/tinyembed.pc`. It can be moved anywhere: the CMake and
pkg-config files and the CLI find the library relative to themselves.
`SHA256SUMS.txt` lists the checksums of all archives.

Model files are not part of a release: export them with
`tools/export_model.py` (see the README).

## Steps

1. **Version.** Set `VERSION` in the `project()` call of `CMakeLists.txt`.
   Before 1.0, a new minor version may break the API and ABI
   ([abi.md](abi.md)).
2. **Changelog.** Rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` and
   add a new empty `## [Unreleased]` above it. The release notes are this
   section.
3. **Checks.** Merge the release branch once CI is green. To try the
   release builds first, start the `Release` workflow by hand: it builds
   and tests every archive without creating a release.
4. **Tag.** Tag the merge commit and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "tinyembed X.Y.Z"
   git push origin vX.Y.Z
   ```

   The workflow builds, tests and packages every archive, then creates the
   release. If a build fails, delete the tag, fix the cause and tag again.
