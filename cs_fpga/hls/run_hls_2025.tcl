# Vitis 2024.2 / 2025.x (Unified): C simulation, synthesis and IP export of the CancerScope INT8 GEMM
# for the AX7Z020B (XC7Z020-2CLG400I).   Run inside fpga\hls:
#     vitis-run --mode hls --tcl run_hls_2025.tcl
# Result: an IP folder (with component.xml) under cs_gemm_comp\ - build_vivado.tcl finds it automatically.
open_component -reset cs_gemm_comp -flow_target vivado
set_top cs_gemm
add_files cs_gemm.cpp
add_files -tb tb_cs_gemm.cpp -cflags "-Wno-unknown-pragmas"
set_part {xc7z020clg400-2}
create_clock -period 10 -name default
csim_design -O -argv "[file normalize ../test_vectors]"
csynth_design
export_design -format ip_catalog -vendor cancerscope -library hls -version 1.0 -display_name "CancerScope INT8 GEMM"
exit
