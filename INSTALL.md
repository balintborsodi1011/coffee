# COFFEE installation guide

Welcome, and thanks for downloading COFFEE. This page takes you from zero to a
running application in about five minutes.

## 1. What you need

| Requirement | Notes |
|---|---|
| **Python 3.10 or newer** | Developed on 3.12. Check with `python --version`. Download from <https://www.python.org/downloads/>. On Windows, tick **"Add python.exe to PATH"** in the installer. |
| **Git** (optional) | Only needed if you want to clone the repository. You can also download a ZIP. |
| A desktop environment | COFFEE is a GUI application (Qt). It won't run on a headless server. |

## 2. Get the code

**With git:**

```bash
git clone https://github.com/balintborsodi1011/coffee.git
cd coffee
```

**Without git:** on the repository page choose **Code ▸ Download ZIP**, unzip it,
and open a terminal in the unzipped `coffee_scriptable` folder.

To get a specific release, e.g. 1.0.1: `git checkout v1.0.1`.

## 3. Create a virtual environment (recommended)

This keeps COFFEE's packages separate from the rest of your system.

**Windows (PowerShell or cmd):**

```bat
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt should now start with `(.venv)`.

## 4. Install the dependencies

```bash
pip install -r requirements.txt
```

This installs PySide6, Matplotlib, NumPy, SciPy, Gmsh and Pillow.

## 5. Start COFFEE

```bash
python main.py
```

The main window should open. For a first look, press **F1** (Help ▸ Command
Reference) to see every scriptable command.

## 6. Optional: build a standalone `COFFEE.exe`

To create a Windows program that runs without Python installed, follow
[BUILD_EXE.md](BUILD_EXE.md) (or run `build_exe.bat`).

## 7. Optional: run the benchmark

```bash
python tests/bench_sparse_vs_dense.py --quick
```

This is a stand-alone sparse-vs-dense solver benchmark. It needs only NumPy and SciPy.
For more accurate memory figures, run `pip install psutil` first. Results are written
to `bench_results/`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized | Reinstall Python with "Add to PATH" ticked, or use `py` (Windows) / `python3` (Linux, macOS). |
| `No module named PySide6` (or another package) | Your virtual environment isn't active. Activate it (step 3) and rerun `pip install -r requirements.txt`. |
| `pip install` fails building a package | Upgrade pip first: `python -m pip install --upgrade pip`. Very new Python versions may lack prebuilt wheels for some packages. Try Python 3.12. |
| Linux: `Could not load the Qt platform plugin "xcb"` | Install the Qt system libraries: `sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libegl1` |
| Window opens but meshing fails | Check that `python -c "import gmsh; print(gmsh.__version__)"` works. If it fails, reinstall with `pip install --force-reinstall gmsh`. |

## Updating to a newer version

```bash
git pull
pip install -r requirements.txt --upgrade
```

See [CHANGELOG.md](CHANGELOG.md) for what changed.

## Still stuck?

Open an issue on the repository and include your operating system, Python version
(`python --version`) and the full error message.
