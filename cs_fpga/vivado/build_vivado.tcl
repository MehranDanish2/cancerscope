# CancerScope - Vivado project for the ALINX AX7Z020B (XC7Z020-2CLG400I)
#   1. build the HLS IP first:   cd fpga/hls  &&  vitis-run --mode hls --tcl run_hls_2025.tcl   (older: vitis_hls -f run_hls.tcl)
#   2. Vivado Tcl console:       cd <...>/fpga/vivado ;  source build_vivado.tcl
# Result: cs_fpga/cs_fpga.xsa (hardware + bitstream) for Vitis.
#
# PS settings come from the AX7Z020B user manual: 33.333 MHz PS clock, DDR3 32-bit, UART1 on MIO48/49,
# SD0 on MIO40-45 with card-detect on MIO47, QSPI on MIO1-6, bank 500 = 3.3 V, bank 501 = 1.8 V.
# If you have ALINX's own PS7 preset (.tcl saved with "Presets > Save configuration" in an ALINX example
# project), put its path in PS_PRESET below - it carries the exact DDR training values for this board.

set PS_PRESET ""                           ;# e.g. "C:/alinx/ax7z020b_ps7_preset.tcl"
set DDR_PART  "MT41K128M16 JT-125"          ;# 512 MB board (2 x MT41K128M16). 1 GB board: "MT41K256M16 RE-125"
set FCLK_MHZ  100

set here [file dirname [file normalize [info script]]]
create_project cs_fpga $here/cs_fpga -part xc7z020clg400-2 -force
# find the exported HLS IP (classic: cs_gemm_prj/sol1/impl/ip, Unified 2024.2+: somewhere under cs_gemm_comp)
proc find_ip {dir} {
    foreach f [glob -nocomplain -directory $dir *] {
        if {[file isfile $f] && [file tail $f] eq "component.xml" && [string match "*impl/ip*" $f]} { return [file dirname $f] }
        if {[file isdirectory $f]} { set r [find_ip $f]; if {$r ne ""} { return $r } }
    }
    return ""
}
set ipdir [find_ip $here/../hls]
if {$ipdir eq ""} { error "HLS IP not found under fpga/hls - run the HLS step (step 3) first" }
puts "using HLS IP: $ipdir"
set_property ip_repo_paths [list $ipdir] [current_project]
update_ip_catalog
create_bd_design cs_bd

set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 processing_system7_0]
if {$PS_PRESET ne ""} {
    source $PS_PRESET                        ;# ALINX preset: DDR, clocks and MIO exactly as ALINX set them
    set_property -dict [apply_preset 0] $ps
} else {
set_property -dict [list \
    CONFIG.PCW_PRESET_BANK0_VOLTAGE {LVCMOS 3.3V} \
    CONFIG.PCW_PRESET_BANK1_VOLTAGE {LVCMOS 1.8V} \
    CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {33.333333} \
    CONFIG.PCW_APU_PERIPHERAL_FREQMHZ {666.666667} \
    CONFIG.PCW_UIPARAM_DDR_PARTNO $DDR_PART \
    CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {32 Bit} \
    CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {533.333313} \
    CONFIG.PCW_UIPARAM_DDR_TRAIN_WRITE_LEVEL {1} \
    CONFIG.PCW_UIPARAM_DDR_TRAIN_READ_GATE {1} \
    CONFIG.PCW_UIPARAM_DDR_TRAIN_DATA_EYE {1} \
    CONFIG.PCW_QSPI_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_QSPI_GRP_SINGLE_SS_ENABLE {1} \
    CONFIG.PCW_SD0_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_SD0_SD0_IO {MIO 40 .. 45} \
    CONFIG.PCW_SD0_GRP_CD_ENABLE {1} \
    CONFIG.PCW_SD0_GRP_CD_IO {MIO 47} \
    CONFIG.PCW_UART1_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_UART1_UART1_IO {MIO 48 .. 49} \
    CONFIG.PCW_UART1_BAUD_RATE {115200} \
] $ps
}
# accelerator clock and ports (always)
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $FCLK_MHZ \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_USE_S_AXI_HP1 {1} CONFIG.PCW_S_AXI_HP1_DATA_WIDTH {64} \
    CONFIG.PCW_USE_S_AXI_HP2 {1} CONFIG.PCW_S_AXI_HP2_DATA_WIDTH {64} \
] $ps
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} $ps

# the HLS block, whatever vendor/library/version it was exported with
set vlnv [lindex [get_ipdefs -filter {NAME == cs_gemm}] 0]
if {$vlnv eq ""} { error "cs_gemm IP not in the catalog - check the HLS export" }
puts "adding $vlnv"
set acc [create_bd_cell -type ip -vlnv $vlnv cs_gemm_0]

# control registers on GP0, the three data ports on their own HP port each (A -> HP0, W -> HP1, C -> HP2)
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {Auto} \
    Clk_slave {Auto} Clk_xbar {Auto} Master {/processing_system7_0/M_AXI_GP0} Slave {/cs_gemm_0/s_axi_control} \
    intc_ip {New AXI Interconnect} master_apm {0}] [get_bd_intf_pins cs_gemm_0/s_axi_control]
foreach {port hp} {m_axi_gmem0 S_AXI_HP0 m_axi_gmem1 S_AXI_HP1 m_axi_gmem2 S_AXI_HP2} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \
        Master /cs_gemm_0/$port Slave /processing_system7_0/$hp ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}] \
        [get_bd_intf_pins processing_system7_0/$hp]
}
assign_bd_address
validate_bd_design
save_bd_design

set wrapper [make_wrapper -files [get_files cs_bd.bd] -top]
add_files -norecurse $wrapper
set_property top cs_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
report_utilization -file $here/utilization.txt
report_timing_summary -file $here/timing.txt
write_hw_platform -fixed -include_bit -force $here/cs_fpga/cs_fpga.xsa
puts "\nDONE: $here/cs_fpga/cs_fpga.xsa  (utilization.txt, timing.txt written next to this script)"
