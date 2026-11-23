@echo off
rem CVF palette search: do.bat SIZES MINUTES [more options of python -m cvdpal.cvf]
rem Example: do.bat 11 60
rem          do.bat 4-11 30 -w 4
setlocal
if "%~2"=="" (
    echo usage: do.bat SIZES MINUTES [options]
    echo   SIZES    palette sizes, e.g. 11 or 4-11 or 5,7
    echo   MINUTES  search time per size
    echo   options  passed on to python -m cvdpal.cvf, e.g. -w 4
    exit /b 2
)
set "SIZES=%~1"
set "MINUTES=%~2"
shift
shift
set "REST="
:rest
if "%~1"=="" goto run
set REST=%REST% %1
shift
goto rest
:run
pushd "%~dp0"
python -m cvdpal.cvf %SIZES% --minutes %MINUTES%%REST%
set "CODE=%ERRORLEVEL%"
popd
exit /b %CODE%
