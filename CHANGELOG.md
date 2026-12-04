# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- C11 library skeleton with a generated version header and export macros.
- `tinyembed-cli` with `--help` and `--version`.
- CMake build with strict warnings, sanitizer and release presets, and CTest
  tests.
- CI for formatting, builds on Linux, macOS and Windows (static and shared),
  and sanitizers, plus Dependabot.
- README, architecture overview, decision records and contributing guide.
