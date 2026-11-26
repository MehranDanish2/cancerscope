# Vitis HLS: C simulation, synthesis and IP export of the CancerScope INT8 GEMM for the AX7Z020B (XC7Z020-2CLG400I)
#   Vitis HLS 2020.2-2023.2:  vitis_hls -f run_hls.tcl
#   Vitis 2024.1 and later:   vitis-run --mode hls --tcl run_hls.tcl
# Result: cs_gemm_prj/sol1/impl/ip  (add this folder to the Vivado IP repository)
open_project -reset cs_gemm_prj
set_top cs_gemm
add_files cs_gemm.cpp
add_files -tb tb_cs_gemm.cpp -cflags "-Wno-unknown-pragmas"
open_solution -reset sol1 -flow_target vivado
set_part {xc7z020clg400-2}
create_clock -period 10 -name default
csim_design -O -argv "[file normalize ../test_vectors]"
csynth_design
export_design -format ip_catalog -vendor cancerscope -library hls -version 1.0 -display_name "CancerScope INT8 GEMM"
exit
