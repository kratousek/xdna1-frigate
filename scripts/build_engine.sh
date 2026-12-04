#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# ADVANCED - not needed to use the detector: the built engine ships in xdnac/pdi_lib.
# Rebuilds the NPU engine xopt_v9 (xdnac/pdi_lib/xopt_v9.pdi + xopt_v9.npu_inst.txt) from engine/ and compares it
# with the shipped one. See docs/BUILDING.md for the toolchain (an iree-amd-aie build with a small patch + Peano).
#
#   IREE_AMD_AIE_BUILD=...  IREE_AMD_AIE_INSTALL=...  PEANO=...  scripts/build_engine.sh [out-dir] [--install]
#
#   IREE_AMD_AIE_BUILD    iree-amd-aie build directory: tools/iree-compile, tools/aie_cdo_gen_test,
#                         lib/libiree-aie-bootgen.a
#   IREE_AMD_AIE_INSTALL  iree-amd-aie install directory (passed as --iree-amd-aie-install-dir)
#   PEANO                 Peano (llvm-aie) install directory: bin/clang, bin/opt, include/, lib/
#   out-dir               default: build/engine
#   --install             copy the result into xdnac/pdi_lib (only needed after changing engine/)
#
# Steps: iree-compile builds the tile engine (a 256x1280 int16 x 1280x128 int8 matmul + requantization) for npu1_4col
# with the microkernels of engine/ukernels and the core loop rewritten by engine/tools/opt_loop.py; the device
# description engine/dev/stock_256x128x128.mlir is then edited by engine/tools/mkdev.py (a_direct, a66),
# aie_cdo_gen_test turns it into CDO streams and bootgen packs those into the PDI.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
E="$ROOT/engine"
: "${IREE_AMD_AIE_BUILD:?set IREE_AMD_AIE_BUILD (iree-amd-aie build directory)}"
: "${IREE_AMD_AIE_INSTALL:?set IREE_AMD_AIE_INSTALL (iree-amd-aie install directory)}"
: "${PEANO:?set PEANO (llvm-aie install directory)}"
OUT_ARG=""; INSTALL=0
for a in "$@"; do
  case "$a" in
    --install) INSTALL=1 ;;
    *) OUT_ARG="$a" ;;
  esac
done
mkdir -p "${OUT_ARG:-$ROOT/build/engine}"
OUT=$(cd "${OUT_ARG:-$ROOT/build/engine}" && pwd)
PY=$(command -v python3)
REAL_OPT="$PEANO/bin/opt"
[ -x "$PEANO/bin/opt.real" ] && REAL_OPT="$PEANO/bin/opt.real"     # some Peano installs wrap opt in a script

rm -rf "$OUT/peano" "$OUT/out" "$OUT/dev"
mkdir -p "$OUT/peano/bin" "$OUT/out" "$OUT/dev"

# 1. Peano wrappers. iree-compile starts the Peano tools with a clean environment, so the wrappers carry the paths:
#    clang compiles our microkernels instead of the ones embedded in iree-amd-aie, opt runs the core-loop rewriter.
ln -s "$PEANO/include" "$OUT/peano/include"
ln -s "$PEANO/lib" "$OUT/peano/lib"
for f in "$PEANO"/bin/*; do
  n=$(basename "$f")
  [ "$n" = clang ] || [ "$n" = opt ] || ln -s "$f" "$OUT/peano/bin/$n"
done
cat > "$OUT/peano/bin/clang" <<EOT
#!/bin/bash
args=()
for a in "\$@"; do
  case "\$a" in
    */matmul.cc|*/trunci.cc|*/zero_fill.cc) alt="$E/ukernels/\$(basename "\$a")"; [ -f "\$alt" ] && a="\$alt" ;;
  esac
  args+=("\$a")
done
exec "$PEANO/bin/clang" "\${args[@]}"
EOT
cat > "$OUT/peano/bin/opt" <<EOT
#!/bin/bash
export XDNAC_PEANO_OPT="$REAL_OPT"
exec "$PY" "$E/tools/opt_loop.py" "\$@"
EOT
chmod +x "$OUT/peano/bin/clang" "$OUT/peano/bin/opt"

# 2. Core ELFs and the instruction stream of the tile engine
"$IREE_AMD_AIE_BUILD/tools/iree-compile" "$E/in.mlir" \
  --iree-hal-target-backends=amd-aie --iree-amdaie-target-device=npu1_4col --iree-amdaie-device-hal=amdxdna \
  --iree-amd-aie-peano-install-dir="$OUT/peano" --iree-amd-aie-install-dir="$IREE_AMD_AIE_INSTALL" \
  --iree-amdaie-enable-ukernels=all --iree-amd-aie-enable-chess-for-ukernel=false \
  --iree-amdaie-enable-infinite-loop-around-core-block=true \
  --iree-hal-dump-executable-intermediates-to="$OUT/out" -o "$OUT/out/out.vmfb" > "$OUT/compile.log" 2>&1 \
  || { echo "iree-compile failed, see $OUT/compile.log:"; grep -E "rror|undefined|overflow|Failed" "$OUT/compile.log" | head -20; exit 1; }
INST=$(ls "$OUT"/out/*.npu_inst.txt | head -1)

# 3. Device description with our edits -> CDO -> PDI
"$PY" "$E/tools/mkdev.py" "$E/dev/stock_256x128x128.mlir" "$OUT/dev/device.mlir" a_direct a66
cp "$OUT"/out/core_*.elf "$OUT/dev/"
"$IREE_AMD_AIE_BUILD/tools/aie_cdo_gen_test" "$OUT/dev/device.mlir" "$OUT/dev" > "$OUT/dev/cdo.log" 2>&1 \
  || { echo "aie_cdo_gen_test failed, see $OUT/dev/cdo.log"; exit 1; }
g++ -O1 "$E/tools/bootgen_main.cpp" "$IREE_AMD_AIE_BUILD/lib/libiree-aie-bootgen.a" -lcrypto -lssl -lpthread \
  -o "$OUT/bootgen"
cat > "$OUT/dev/design.bif" <<EOT
all:
{
  id_code = 0x14ca8093
  extended_id_code = 0x01
  image
  {
    name=aie_image, id=0x1c000000
    { type=cdo
      file=$OUT/dev/aie_cdo_elfs.bin
      file=$OUT/dev/aie_cdo_init.bin
      file=$OUT/dev/aie_cdo_switches.bin
      file=$OUT/dev/aie_cdo_enable.bin
    }
  }
}
EOT
(cd "$OUT/dev" && "$OUT/bootgen" -arch versal -image design.bif -o design.pdi -w > bootgen.log 2>&1) \
  || { echo "bootgen failed, see $OUT/dev/bootgen.log"; exit 1; }
cp "$OUT/dev/design.pdi" "$OUT/xopt_v9.pdi"
cp "$INST" "$OUT/xopt_v9.npu_inst.txt"

# 4. Compare with the shipped engine
LIB="$ROOT/xdnac/pdi_lib"
for f in xopt_v9.pdi xopt_v9.npu_inst.txt; do
  if cmp -s "$OUT/$f" "$LIB/$f"; then echo "$f: identical to the shipped engine"; else echo "$f: DIFFERS from the shipped engine"; fi
done
if [ "$INSTALL" = 1 ]; then
  cp "$OUT/xopt_v9.pdi" "$OUT/xopt_v9.npu_inst.txt" "$LIB/"
  echo "installed into $LIB (recompile the packages, then run python3 -m xdnac.verify2)"
fi
