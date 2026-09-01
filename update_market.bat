@echo off
:: Nightly market update. All stage sequencing, exit-code checking and run
:: recording lives in run_pipeline.py -- this file only launches it.
::
:: run_pipeline.py sets PYTHONUTF8=1 for every child process. Without that,
:: Windows Python encodes redirected stdout as cp1252 and the emoji in
:: ingest.py raise UnicodeEncodeError before any work happens -- which is
:: exactly how this job died unnoticed between 1 Aug and 31 Aug 2026.

cd /d "D:\Workspace\Stock Predictor"

py -3.13 run_pipeline.py
set RESULT=%ERRORLEVEL%

if %RESULT% NEQ 0 (
    echo.
    echo *** PIPELINE FAILED ^(exit %RESULT%^) -- see the logs\ folder ***
    exit /b %RESULT%
)

echo.
echo Pipeline completed successfully.
exit /b 0
