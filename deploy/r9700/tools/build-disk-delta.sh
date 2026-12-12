#!/usr/bin/env bash
# Build the disk-rewrite-delta candidate WITHOUT touching production (bin/strata, build-r9700).
# Run only when Strata is idle: it uses 1-2 cores and up to 4 GiB RAM for a long time.
set -euo pipefail
export PATH=/home/rambhatt/.local/opt/Strata/.venv/bin:$PATH   # cmake + ninja used for production
export HIPFLAGS="--rocm-path=/opt/rocm/core-10.1 --rocm-device-lib-path=/opt/rocm/core-10.1/lib/llvm/amdgcn/bitcode"   # production CMAKE_HIP_FLAGS
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
B=build-r9700-diskdelta
CFG=(-S engine -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF
     -DSTRATA_ENABLE_SYCL=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGPU_TARGETS=gfx1201 -DSTRATA_BUILD_TESTS=OFF -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.1
     -DCMAKE_MAKE_PROGRAM=/home/rambhatt/.local/opt/Strata/.venv/bin/ninja)
[ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 4 ] || { echo "less than 4 GiB free on /"; exit 1; }
exec systemd-run --user --scope --quiet -p MemoryHigh=3G -p MemoryMax=4G -p CPUWeight=1 -p IOWeight=1 \
  nice -n 19 ionice -c3 bash -c "echo 1000 > /proc/self/oom_score_adj; cmake ${CFG[*]} && cmake --build $B --target strata -j2 && sha256sum $B/strata" \
  2>&1 | tee build-disk-delta.log
