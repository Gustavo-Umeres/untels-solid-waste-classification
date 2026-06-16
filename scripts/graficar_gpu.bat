@echo off
echo =====================================================================
echo   GENERANDO GRAFICOS CIENTIFICOS EN ALTA RESOLUCION (DPI 300)
echo =====================================================================
echo Se utilizara el entorno aislado 'garbage_env' para graficacion.
echo =====================================================================
echo.

:: Detectar ruta de conda.exe dinámicamente
set "CONDA_PATH="
if exist "%USERPROFILE%\anaconda3\Scripts\conda.exe" (
    set "CONDA_PATH=%USERPROFILE%\anaconda3\Scripts\conda.exe"
) else if exist "%USERPROFILE%\miniconda3\Scripts\conda.exe" (
    set "CONDA_PATH=%USERPROFILE%\miniconda3\Scripts\conda.exe"
) else if exist "C:\ProgramData\anaconda3\Scripts\conda.exe" (
    set "CONDA_PATH=C:\ProgramData\anaconda3\Scripts\conda.exe"
) else if exist "C:\ProgramData\miniconda3\Scripts\conda.exe" (
    set "CONDA_PATH=C:\ProgramData\miniconda3\Scripts\conda.exe"
) else if exist "C:\Users\Alumno\miniconda3\Scripts\conda.exe" (
    set "CONDA_PATH=C:\Users\Alumno\miniconda3\Scripts\conda.exe"
) else (
    echo [ERROR] No se encontro conda.exe en las rutas habituales.
    echo Asegurate de tener Anaconda o Miniconda instalado.
    pause
    exit /b 1
)

:: Configurar PATH para evitar problemas de SSL con OpenSSL
for %%i in ("%CONDA_PATH%") do set "CONDA_DIR=%%~dpi"
set "PATH=%CONDA_DIR%;%CONDA_DIR%..\Library\bin;%PATH%"

"%CONDA_PATH%" run -n garbage_env --no-capture-output python graficos_investigacion.py
echo.
echo =====================================================================
echo   GRAFICOS GENERADOS EXITOSAMENTE
echo =====================================================================
pause
