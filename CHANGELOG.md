# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

### Added
- Project scaffold: src layout, uv, ruff, mypy (strict), pytest, pre-commit, GitHub Actions CI.
- `litellm` is a core dependency (it resolves cleanly on Python 3.14) and is imported lazily, only by the
  real runner and the LLM planner.
