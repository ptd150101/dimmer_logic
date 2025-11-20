@echo off
setlocal

REM =====================================================
REM Usage:
REM   run_encrypt.bat [HTTP_PROXY] [HTTPS_PROXY]
REM
REM   HTTP_PROXY  : e.g. http://192.168.15.186:8088
REM   HTTPS_PROXY : if omitted, HTTPS proxy will use HTTP_PROXY
REM
REM   This batch script:
REM     - Obfuscates the source code with Pyarmor using --outer
REM     - Does NOT include any key file in the output
REM     - Produces a common "dist" directory that requires an external
REM       Pyarmor key (pyarmor.rkey) at runtime.
REM =====================================================

REM --- Configure proxy from arguments (optional) ---
if not "%~1"=="" (
    set "http_proxy=%~1"
)
if not "%~2"=="" (
    set "https_proxy=%~2"
) else (
    if not "%~1"=="" (
        set "https_proxy=%~1"
    )
)

REM Set both lowercase and uppercase variants for compatibility
if defined http_proxy (
    echo HTTP proxy: %http_proxy%
    set "HTTP_PROXY=%http_proxy%"
)
if defined https_proxy (
    echo HTTPS proxy: %https_proxy%
    set "HTTPS_PROXY=%https_proxy%"
)

REM --- Force Python to use UTF-8 to avoid cp932 decoding issues ---
set "PYTHONUTF8=1"

echo --- Cleaning up previous build ---
if exist dist (
    rmdir /s /q dist
)
mkdir dist

echo --- Obfuscating 'app' and 'flows' packages with --outer ---
pyarmor gen -O dist --outer -r ^
  --exclude app\acceleration\cpu_kernels.py ^
  --exclude app\acceleration\gpu_kernels.py ^
  app flows

REM If you also need to obfuscate other packages (e.g. "flows"),
REM add similar commands here, always with --outer, for example:
REM echo --- Obfuscating 'flows' package with --outer ---
REM pyarmor gen -O dist --outer -r flows

echo --- Copying 'data' directory ---
if exist data (
    xcopy /E /I /Y data dist\data >nul
) else (
    echo Warning: 'data' directory not found. Skipping.
)

echo --- Copying '.env' file ---
if exist .env (
    copy .env dist\ >nul
) else (
    echo Warning: .env file not found. Skipping.
)

echo --- Restoring original kernel files in output ---
echo Overwriting obfuscated kernels with original source files...
if not exist dist\app\acceleration (
    mkdir dist\app\acceleration
)
copy /Y app\acceleration\cpu_kernels.py dist\app\acceleration\ >nul
copy /Y app\acceleration\gpu_kernels.py dist\app\acceleration\ >nul

echo.
echo --- Build completed. Output is in the 'dist' directory. ---
echo NOTE:
echo   This build uses Pyarmor with --outer.
echo   An external Pyarmor key (pyarmor.rkey) must be deployed
echo   separately on each customer PC and referenced via PYARMOR_RKEY.
echo.

echo =====================================================
echo Next steps to prepare per-customer keys
echo =====================================================
echo 1. On each target PC, run the following command to get
echo    the Machine ID and hardware information:
echo.
echo       python -m pyarmor.cli.hdinfo
echo.
echo    Write down at least:
echo       - Machine ID
echo       - Harddisk serial number and/or MAC address
echo.
echo 2. On this build machine, generate a key using the
echo    expiration date and machine information.
echo    Examples:
echo.
echo       pyarmor gen key -O keys\CUSTOMER_NAME -e YYYY-MM-DD -b "*MID:<MACHINE_ID>"
echo       pyarmor gen key -O keys\CUSTOMER_NAME -e YYYY-MM-DD -b "*HARDDISK:<DISK_SERIAL>"
echo.
echo 3. Copy the generated key file "pyarmor.rkey" from
echo    the output directory (e.g. keys\CUSTOMER_NAME\pyarmor.rkey)
echo    to the customer PC.
echo.
echo    Place it in a secure location on the customer PC,
echo    for example:
echo       C:\keys\CUSTOMER_NAME\pyarmor.rkey
echo.
echo    Then set PYARMOR_RKEY on the customer PC before
echo    running the application, for example:
echo.
echo       set PYARMOR_RKEY=C:\keys\CUSTOMER_NAME\pyarmor.rkey
echo       python app.py
echo.
echo =====================================================

endlocal
