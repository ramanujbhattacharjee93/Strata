#!/bin/bash
set -euo pipefail
V=/home/rambhatt/.local/opt/Strata/.venv
R=/opt/rocm/core-10.1
S=/home/rambhatt/.local/opt/Strata-loop/engine
B=/home/rambhatt/.local/opt/Strata-loop/build-loop
export PATH=$V/bin:$PATH
cmake -S $S -B $B -G Ninja -DCMAKE_MAKE_PROGRAM=$V/bin/ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode" \
  -DCMAKE_PREFIX_PATH=$R -Dhip_DIR=$R/lib/cmake/hip -Dhipblas_DIR=$R/lib/cmake/hipblas \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_BUILD_CONVERSATION_TESTS=OFF -DSTRATA_BUILD_HY4=OFF \
  -DSTRATA_BUILD_INKLING=ON -DSTRATA_BUILD_INKLING2=ON -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_GFX1012_PORTABLE_DOT=OFF -DSTRATA_HIP_GFX906=OFF -DSTRATA_INK_BUILD_PREFIX_TESTS=OFF \
  -DSTRATA_KEEP_SYMBOLS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_PARITY_GFX1100_QSA_SCORES=OFF \
  -DSTRATA_PORTABLE=OFF -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_WERROR=OFF -DSTRATA_WINDOW_MAX_T=auto \
  -DSTRATA_PLE_FIXTURE_DIR=/home/rambhatt/.local/opt/Strata-up/engine/bench/micro
cmake --build $B --target strata hip_loop_adapter_parity -j12
