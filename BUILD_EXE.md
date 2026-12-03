# Building COFFEE.exe from source

This guide turns the source code into a standalone Windows program that runs
**without Python being installed**. It uses [PyInstaller](https://pyinstaller.org/).

> An exe built this way only runs on the operating system it was built on.
> To get a Windows `.exe` you must build on Windows (macOS/Linux builds are covered at the end).

## 1. Prerequisites

- Windows 10/11, 64-bit
- **Python 3.10+** (3.12 recommended), added to PATH, 64-bit
- The source code: `git clone https://github.com/balintborsodi1011/coffee.git`
  (or **Code ▸ Download ZIP** on GitHub)
- About 2 GB of free disk space for the build

## 2. Set up the environment

Open a terminal (cmd or PowerShell) in the project folder:

```bat
cd coffee
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Check that the app runs from source before building:

```bat
python main.py
```

Close it again once the window opens.

## 3. Build (easy way)

```bat
build_exe.bat
```

The script installs PyInstaller, locates the Gmsh library, and builds the program.
It takes a few minutes. When it finishes you'll have:

```
dist\
  COFFEE\
    COFFEE.exe      <- double-click to run
    _internal\      <- required libraries; must stay next to the exe
```

## 4. Build (manual way)

This is exactly what `build_exe.bat` does:

```bat
pip install pyinstaller
python -c "import gmsh; print(gmsh.lib._name)"
```

The second command prints the path of the Gmsh DLL. Use it in the build command
(replace `<GMSH_DLL>` with that path):

```bat
python -m PyInstaller --noconfirm --clean --windowed --name COFFEE --specpath build ^
  --collect-submodules feaapp ^
  --hidden-import matplotlib.backends.backend_qtagg ^
  --add-binary "<GMSH_DLL>;." ^
  main.py
```

What the options mean:

| Option | Purpose |
|---|---|
| `--windowed` | No black console window behind the GUI. |
| `--name COFFEE` | Names the program `COFFEE.exe`. |
| `--collect-submodules feaapp` | Includes every module of the `feaapp` package, including ones that are only loaded at runtime. |
| `--hidden-import ...backend_qtagg` | `main.py` selects Matplotlib's `QtAgg` backend by name, which PyInstaller can't see on its own. |
| `--add-binary "<GMSH_DLL>;."` | Gmsh loads its C library at runtime, so it must be copied in explicitly. |
| `--specpath build` | Keeps the generated `.spec` file inside `build/` (git-ignored). |

## 5. Test the exe

1. Double-click `dist\COFFEE\COFFEE.exe`.
2. Make a quick model and **generate a mesh**. This confirms Gmsh was bundled correctly.
3. Run a small solve and open a post-processing view. This exercises SciPy and Matplotlib.

Test on a machine **without Python** if you can, since that is the real test.

## 6. Share it

Zip the **whole** `dist\COFFEE` folder (not just the exe) and send that. A typical
build is a few hundred MB uncompressed. On GitHub, attach the zip to a **Release**
(for example `COFFEE-1.0.1-windows.zip` on the `v1.0.1` release) instead of committing it
to the repository. `dist/` and `build/` are already in `.gitignore`.

## Troubleshooting

| Problem | Fix |
|---|---|
| The exe flashes and closes | Rebuild **without** `--windowed` (remove it from the command) and run `COFFEE.exe` from a terminal to see the error message. |
| `ModuleNotFoundError: ...` when running the exe | Add `--hidden-import <module name>` to the build command and rebuild. |
| Meshing fails or `Could not find Gmsh library` | Confirm that the DLL printed by `python -c "import gmsh; print(gmsh.lib._name)"` exists and was passed to `--add-binary`. |
| `build_exe.bat` says it can't find Gmsh | Your virtual environment isn't active or packages aren't installed. Run `pip install -r requirements.txt` again. |
| Windows SmartScreen or antivirus warns about the exe | Common for unsigned PyInstaller programs. Code-signing certificates remove the warning but cost money. If you distribute it, mention this in your release notes. |
| Build is slow or huge | Normal for Qt + SciPy + Matplotlib. Always build in a clean virtual environment so unrelated packages aren't pulled in. |
| Old build behaves strangely | Delete the `build` and `dist` folders and rebuild (`--clean` is already used). |

## Single-file exe (optional)

For one `COFFEE.exe` with no `_internal` folder, add `--onefile` to the build command.
Starting the program will be slower, because it unpacks itself to a temp folder every time,
and antivirus tools flag it more often. The folder build above is recommended.

## Building on macOS or Linux

The same PyInstaller command works, with two changes: use `:` instead of `;` in
`--add-binary` (`--add-binary "/path/to/libgmsh:."`), and use `\` instead of `^` for line breaks.
You'll get a native app for that system, not a Windows exe.

## Versioning your builds

Update `__version__` in `feaapp/__init__.py` before building a release, and name the zip after it.
