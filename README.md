# ☕ COFFEE — Computational Framework for Finite Element Engineers

**Welcome!** COFFEE is a desktop finite element application for 2D solid mechanics
and heat transfer, with a GUI and a fully scriptable console.
Current version: **1.0.1** · [Changelog](CHANGELOG.md) · [License (MIT)](LICENSE)

---

## 🚀 Quick installation

You need **Python 3.10+** (and optionally Git). Then:

```bash
# 1. Get the code
git clone https://github.com/balintborsodi1011/coffee.git
cd coffee

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python main.py
```

No Git? Click **Code ▸ Download ZIP** on the repository page, unzip it, and start at step 2.

👉 **Full step-by-step guide with troubleshooting: [INSTALL.md](INSTALL.md)**

🪟 **Want a standalone Windows program (`COFFEE.exe`)?** Build it from source with
[BUILD_EXE.md](BUILD_EXE.md), or just run `build_exe.bat`.

---

## Features

- Geometry, meshing (Gmsh), materials, physics, solving and post-processing panels
- Solid mechanics and heat transfer, stationary and transient studies
- Console scripting: every GUI action is available as a command
  (e.g. `add_disk(0, 0, 1, 1)`, `generate_mesh(...)`, `solve()`)
- Built-in command reference: **Help ▸ Command Reference (F1)**, generated from the
  command registry so it never goes stale
- See `feaapp/SCRIPTABILITY_NOTES.md` for scripting status and roadmap

## Project layout

```
main.py               Application entry point
build_exe.bat         Builds COFFEE.exe with PyInstaller (see BUILD_EXE.md)
feaapp/               Application package
  kernel.py             FEM kernel
  solver.py             Solvers
  commands.py           Scriptable command registry
  main_window.py        Main window and console
  panels_*.py           GUI panels
  docs/                 In-app documentation viewer and content
tests/
  bench_sparse_vs_dense.py   Stand-alone sparse-vs-dense solver benchmark
compare_validation.py Compare COFFEE results against ANSYS (edit file paths first)
```

## Benchmark

```bash
python tests/bench_sparse_vs_dense.py --quick     # a few minutes
python tests/bench_sparse_vs_dense.py             # full run (tens of minutes)
```

Needs only NumPy and SciPy. Results go to `bench_results/`. Run
`python tests/bench_sparse_vs_dense.py --verify-coffee .` from the project root to
check that the benchmark's embedded copies still match `feaapp/solver.py`.

## Validation script

`compare_validation.py` needs `pandas` (`pip install -r requirements-dev.txt`) and
contains hard-coded Windows paths (`E:\coffee\validation\...`); change them to point
at your own data before running.

## Versioning

This project uses [Semantic Versioning](https://semver.org/). The version is
defined once, in `feaapp/__init__.py` (`__version__`), and each release is tagged
in git as `vMAJOR.MINOR.PATCH`.

`MODEL_FORMAT_VERSION` in `feaapp/data_model.py` is the saved-model file format
version and is versioned independently of the application.

## License

Released under the [MIT License](LICENSE).
