@echo off
REM ---------------------------------------------------------------
REM  Build COFFEE.exe with PyInstaller (Windows).
REM  Run from an activated virtual environment that already has
REM  the packages from requirements.txt installed.
REM  Output: dist\COFFEE\COFFEE.exe
REM ---------------------------------------------------------------
setlocal
cd /d "%~dp0"

echo [1/4] Installing PyInstaller...
python -m pip install --upgrade pyinstaller || goto :error

echo [2/4] Locating the Gmsh shared library...
set "GMSH_LIB="
for /f "delims=" %%i in ('python -c "import gmsh; print(gmsh.lib._name)"') do set "GMSH_LIB=%%i"
if not defined GMSH_LIB goto :nogmsh
if not exist "%GMSH_LIB%" goto :nogmsh
echo       Found: %GMSH_LIB%

echo [3/4] Building (this takes a few minutes)...
python -m PyInstaller --noconfirm --clean --windowed ^
  --name COFFEE ^
  --specpath build ^
  --collect-submodules feaapp ^
  --hidden-import matplotlib.backends.backend_qtagg ^
  --add-binary "%GMSH_LIB%;." ^
  main.py || goto :error

echo [4/4] Done.
echo.
echo   Your program is in:  dist\COFFEE\COFFEE.exe
echo   To share it, zip the whole dist\COFFEE folder.
exit /b 0

:nogmsh
echo ERROR: could not find the Gmsh library. Run:  pip install -r requirements.txt
exit /b 1

:error
echo.
echo ERROR: the build failed. See the messages above and BUILD_EXE.md.
exit /b 1
