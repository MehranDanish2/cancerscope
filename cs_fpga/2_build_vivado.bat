@echo off
rem CancerScope - Stage 3: build the chip design + bitstream with Vivado 2025.2  (double-click to run)
title CancerScope - Stage 3 (Vivado)
set SRC=%~dp0.
set LOGS=%~dp0logs
if not exist "%LOGS%" mkdir "%LOGS%"
echo [1/3] Updating C:\cs_fpga from the fpga folder ...
robocopy "%SRC%" "C:\cs_fpga" /E /XD sd_card logs uart_runs cs_gemm_comp /NFL /NDL /NJH /NJS /NP >nul
echo [2/3] Loading the AMD tools ...
call "C:\AMDDesignTools\2025.2\Vivado\settings64.bat"
cd /d C:\cs_fpga\vivado
echo [3/3] Running Vivado: block design, synthesis, implementation, bitstream (30-60 minutes, please wait) ...
echo       live log: C:\cs_fpga\vivado\vivado_build.log
call vivado -mode batch -nojournal -log C:\cs_fpga\vivado\vivado_build.log -source build_vivado.tcl > nul 2>&1
echo.
echo ---------------- last lines of the log ----------------
powershell -NoProfile -Command "Get-Content 'C:\cs_fpga\vivado\vivado_build.log' -Tail 30"
copy /Y "C:\cs_fpga\vivado\vivado_build.log" "%LOGS%\vivado_build.log" >nul
if exist "C:\cs_fpga\vivado\timing.txt" copy /Y "C:\cs_fpga\vivado\timing.txt" "%LOGS%\timing.txt" >nul
if exist "C:\cs_fpga\vivado\utilization.txt" copy /Y "C:\cs_fpga\vivado\utilization.txt" "%LOGS%\utilization.txt" >nul
if exist "C:\cs_fpga\vivado\cs_fpga\cs_fpga.xsa" copy /Y "C:\cs_fpga\vivado\cs_fpga\cs_fpga.xsa" "%LOGS%\cs_fpga.xsa" >nul
echo.
echo Finished. Logs copied to fpga\logs - tell Claude it is done.
pause
