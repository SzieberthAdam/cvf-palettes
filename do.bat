@echo off
rem CVF palettes: the everyday commands.  "do.bat" alone prints the help.
rem
rem   do.bat status [SIZES]             how far each size has got
rem   do.bat auto TIME [SIZES]          a working time spread over the collection: 5h, 90m, 1h30m or until 07:00
rem   do.bat night TIME [SIZES]         the same, slower and quieter: fewer workers, half the time computing
rem   do.bat search SIZES MINUTES       local search on the given sizes, MINUTES each
rem   do.bat prove SIZE [MINUTES]       start or continue the all-check (exhaustive search) of one size
rem   do.bat write SIZES                write the palette files from the saved optima, without searching
rem
rem SIZES: 11, 7-16 or 5,7.  Extra options go on to Python, e.g. -w 4 for 4 worker processes.
rem Ctrl+C stops any of them; what was found is saved, and the next run continues from there.
setlocal
pushd "%~dp0"
set "CMD=%~1"
if "%CMD%"=="" goto help
if /i "%CMD%"=="help" goto help
if /i "%CMD%"=="-h" goto help
if /i "%CMD%"=="status" goto status
if /i "%CMD%"=="auto" goto auto
if /i "%CMD%"=="night" goto night
if /i "%CMD%"=="search" goto search
if /i "%CMD%"=="prove" goto prove
if /i "%CMD%"=="write" goto write
rem The old form, do.bat SIZES MINUTES, is the local search.
if not "%~2"=="" goto search_old
echo unknown command: %CMD%
echo.
goto help

:status
python -m cvdpal.plan status %2 %3 %4 %5 %6 %7 %8 %9
goto end

:auto
if "%~2"=="" goto help
python -m cvdpal.plan auto %2 %3 %4 %5 %6 %7 %8 %9
goto end

:night
if "%~2"=="" goto help
python -m cvdpal.plan auto %2 -w 3 -ld 50 %3 %4 %5 %6 %7 %8 %9
goto end

:search
if "%~3"=="" goto help
python -m cvdpal.cvf %2 --minutes %3 %4 %5 %6 %7 %8 %9
goto end

:search_old
python -m cvdpal.cvf %1 --minutes %2 %3 %4 %5 %6 %7 %8 %9
goto end

:prove
if "%~2"=="" goto help
set "MIN=%~3"
if "%MIN%"=="" set "MIN=0"
python -m cvdpal.cvf %2 --bruteforce --minutes %MIN% %4 %5 %6 %7 %8 %9
goto end

:write
if "%~2"=="" goto help
python -m cvdpal.cvf %2 --write-only %3 %4 %5 %6 %7 %8 %9
goto end

:help
echo CVF palettes
echo.
echo   do.bat status [SIZES]
echo       How far each size has got: exact, proven, the share of a proof under way,
echo       or local search only; the best quality, the local searches run, and the
echo       number of all palettes of the size.
echo.
echo   do.bat auto TIME [SIZES]
echo       Work for a given time and spread it over the collection, e.g.
echo         do.bat auto 5h          five hours
echo         do.bat auto 07:00       until seven in the morning
echo         do.bat auto 5h 10-16    five hours on CVF10 to CVF16 only
echo       Without SIZES it takes every size that has a local search only, the
echo       "x of y" sizes on the website, CVF07 to CVF16 today.  It works in slices
echo       of 20 minutes (-s 30 for 30) and gives each slice to the size that needs
echo       it most: the large sizes first, and more to a size that has just improved.
echo.
echo   do.bat night TIME [SIZES]
echo       The same as auto, but cooler and quieter for the night: 3 worker processes
echo       instead of 6, and every process pauses as long as it computes (-ld 50).
echo         do.bat night 07:00      until seven in the morning
echo       -ld 30 is quieter still, -w 2 -ld 50 too; any command takes -ld PERCENT.
echo.
echo   do.bat search SIZES MINUTES
echo       Local search on the given sizes, MINUTES each, e.g.
echo         do.bat search 11 60     one hour on CVF11
echo         do.bat search 7-16 30   half an hour on each of CVF07 to CVF16
echo.
echo   do.bat prove SIZE [MINUTES]
echo       The all-check: the exhaustive search that proves the best palette of a
echo       size, or finds a better one.  Without MINUTES it runs until it is done.
echo       It always continues where the last run stopped, so it can be done in
echo       parts: "do.bat prove 6 120" is two hours of the CVF06 proof, and the same
echo       command again is the next two hours.  "do.bat status" shows the share done.
echo       It needs the local search of the size first, which gives its starting value.
echo.
echo   do.bat write SIZES
echo       Write the palette files of data\cvf from the saved optima, without searching.
echo.
echo SIZES: 11, 7-16 or 5,7.  Extra options go on to Python, e.g. -w 4 for 4 worker
echo processes; "python -m cvdpal.cvf -h" and "python -m cvdpal.plan auto -h" list them all.
echo Ctrl+C stops any command; what was found is saved, and the next run continues.
popd
exit /b 2

:end
set "CODE=%ERRORLEVEL%"
popd
exit /b %CODE%
