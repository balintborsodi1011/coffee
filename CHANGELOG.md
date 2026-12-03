# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/) and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.1] - 2026-12-03

### Added
- Initial import into version control.
- `README.md` with quick installation guide, and detailed `INSTALL.md`.
- MIT `LICENSE`.
- `.gitignore`, `requirements.txt`, `requirements-dev.txt`.
- `tests/bench_sparse_vs_dense.py`, a stand-alone sparse-vs-dense solver benchmark.
- `__version__` in `feaapp/__init__.py`.
- `BUILD_EXE.md` guide and `build_exe.bat` script for building a standalone Windows exe with PyInstaller.

### Changed
- Renamed entry point `main_v6.py` to `main.py`.
- `tests/` now contains only the benchmark.

### Removed
- Old validation scripts `tests/plate_heat_transfer.py` and
  `tests/plane_strain_thermal_check.py`.

[Unreleased]: https://github.com/balintborsodi1011/coffee/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/balintborsodi1011/coffee/releases/tag/v1.0.1
