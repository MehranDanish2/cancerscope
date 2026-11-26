# Vitis (classic IDE, 2019.2 - 2023.1): create the bare-metal platform + application from the Vivado .xsa
#   xsct create_vitis_xsct.tcl          (run inside fpga/vitis)
# Then: Vitis IDE -> File > Switch workspace -> fpga/vitis/ws, or just program the board (see README).
set here [file dirname [file normalize [info script]]]
setws $here/ws
platform create -name cs_platform -hw $here/../vivado/cs_fpga/cs_fpga.xsa -proc ps7_cortexa9_0 -os standalone -out $here/ws
bsp setlib -name xilffs
platform generate
app create -name cs_app -platform cs_platform -domain standalone_domain -template {Empty Application}
foreach f {cs_layout.h cs_model.h cs_model.c cs_run.h cs_run.c cs_uart.c main_zynq.c} { importsources -name cs_app -path $here/../ps/$f }
app config -name cs_app compiler-optimization {Optimize most (-O3)}
app config -name cs_app compiler-misc {-mfpu=neon -funsafe-math-optimizations -ftree-vectorize -ffp-contract=off}
app config -name cs_app libraries m
# 1 MB stack (default 8 KB is too small)
set ld $here/ws/cs_app/src/lscript.ld
set fh [open $ld r]; set t [read $fh]; close $fh
regsub {_STACK_SIZE = DEFINED\(_STACK_SIZE\) \? _STACK_SIZE : 0x[0-9A-Fa-f]+;} $t {_STACK_SIZE = DEFINED(_STACK_SIZE) ? _STACK_SIZE : 0x100000;} t
set fh [open $ld w]; puts -nonewline $fh $t; close $fh
app build -name cs_app
puts "\nDONE: $here/ws/cs_app/Debug/cs_app.elf"
