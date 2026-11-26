# Vitis Unified IDE (2023.2 and later): create the bare-metal platform + application from the Vivado .xsa
#   vitis -s create_vitis.py           (run inside fpga/vitis)
import os, re, vitis
here = os.path.dirname(os.path.abspath(__file__))
ws = os.path.join(here, "ws")
client = vitis.create_client(); client.set_workspace(path=ws)
plat = client.create_platform_component(name="cs_platform", hw_design=os.path.join(here, "..", "vivado", "cs_fpga", "cs_fpga.xsa"),
                                        os="standalone", cpu="ps7_cortexa9_0", domain_name="standalone_ps7_cortexa9_0")
dom = plat.get_domain("standalone_ps7_cortexa9_0")
dom.set_lib("xilffs")
plat.build()
xpfm = client.find_platform_in_repos("cs_platform")
app = client.create_app_component(name="cs_app", platform=xpfm, domain="standalone_ps7_cortexa9_0", template="empty_application")
for f in ["cs_layout.h", "cs_model.h", "cs_model.c", "cs_run.h", "cs_run.c", "cs_uart.c", "main_zynq.c"]:
    app.import_files(from_loc=os.path.join(here, "..", "ps"), files=[f], dest_dir_in_cmp="src")
app.set_app_config(key="USER_COMPILE_OPTIMIZATION_LEVEL", values="-O3")
app.set_app_config(key="USER_COMPILE_OTHER_FLAGS", values="-mfpu=neon -funsafe-math-optimizations -ftree-vectorize -ffp-contract=off")
app.set_app_config(key="USER_LINK_LIBRARIES", values="m")
ld = os.path.join(ws, "cs_app", "src", "lscript.ld")
if os.path.exists(ld):
    t = re.sub(r"_STACK_SIZE = DEFINED\(_STACK_SIZE\) \? _STACK_SIZE : 0x[0-9A-Fa-f]+;",
               "_STACK_SIZE = DEFINED(_STACK_SIZE) ? _STACK_SIZE : 0x100000;", open(ld).read())
    open(ld, "w").write(t)
app.build()
print("DONE:", os.path.join(ws, "cs_app", "build", "cs_app.elf"))
