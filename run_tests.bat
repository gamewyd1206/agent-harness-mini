@echo off
chcp 65001 >nul
echo === Running agent-harness-mini automated tests (Global Python 3.10+) ===
python -m unittest discover -s tests -v
if %ERRORLEVEL% NEQ 0 (
    echo [FAILED] Tests failed.
    pause
    exit /b 1
)
echo [OK] All tests passed!
pause
