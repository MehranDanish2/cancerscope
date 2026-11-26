@echo off
rem CancerScope - Stage 2: build the FPGA circuit with Vitis HLS 2025.2  (double-click to run)
rem Works around the "( )" in the project path by building in C:\cs_fpga; logs come back to fpga\logs
title CancerScope - Stage 2 (Vitis HLS)
set SRC=%~dp0.
set LOGS=%~dp0logs
if not exist "%LOGS%" mkdir "%LOGS%"
echo [1/3] Copying the fpga folder to C:\cs_fpga (without sd_card) ...
robocopy "%SRC%" "C:\cs_fpga" /E /XD sd_card logs uart_runs cs_gemm_comp /NFL /NDL /NJH /NJS /NP >nul
if not exist "C:\cs_fpga\hls\run_hls_2025.tcl" goto copyfail
echo [2/3] Loading the AMD tools ...
call "C:\AMDDesignTools\2025.2\Vitis\settings64.bat"
cd /d C:\cs_fpga\hls
echo [3/3] Running Vitis HLS: C simulation, synthesis, export (10-20 minutes, please wait) ...
echo       live log: C:\cs_fpga\hls\hls_log.txt
call vitis-run --mode hls --tcl run_hls_2025.tcl > C:\cs_fpga\hls\hls_log.txt 2>&1
echo.
echo ---------------- last lines of the log ----------------
powershell -NoProfile -Command "Get-Content 'C:\cs_fpga\hls\hls_log.txt' -Tail 40"
copy /Y "C:\cs_fpga\hls\hls_log.txt" "%LOGS%\hls_log.txt" >nul
if exist "C:\cs_fpga\test_vectors\csim_result.txt" copy /Y "C:\cs_fpga\test_vectors\csim_result.txt" "%LOGS%\csim_result.txt" >nul
if exist "C:\cs_fpga\test_vectors\csim_result.txt" type "C:\cs_fpga\test_vectors\csim_result.txt"
robocopy "C:\cs_fpga\hls\cs_gemm_comp" "%LOGS%\hls_reports" *.rpt *.log /S /NFL /NDL /NJH /NJS /NP >nul
echo.
echo Finished. Log copied to fpga\logs\hls_log.txt - tell Claude it is done.
pause
goto :eof
:copyfail
echo Copy to C:\cs_fpga failed - is the C: drive writable?
pause
