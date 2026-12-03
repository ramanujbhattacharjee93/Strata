# Looped Qwen3.8-Flash-Next on the R9700: parked experiment (2026-12-02)

Status: **parked, not deployed.** Production stays on `r9700-upstream-0.1.69`.

## What this branch is

`looped-r9700` = production `da5eafb` + the publisher's opt-in recurrent-depth adapter
(`alesha-pro/Strata` `feat/looped-qwen4exp`: a264c208, 0ae912ba, 3c6d9b69, 110d2e4c), plus:

- `engine/src/core/verify.cpp`: conflict resolution with our decode fusions. `STRATA_FZ_ROUTE` is turned off on
  layers whose router has a loop LoRA (the LoRA runs between the router GEMV and the top-10).
- `engine/tests/hip/loop_adapter_parity.cpp` + CMake test `hip_loop_adapter_parity` (from the AMD 9070 XT port
  bundle): adapter math against an FP64 host oracle. Passes on the R9700 (gfx1201, ROCm core 10.1).
- `build-loop.sh`: the separate build (production's CMake cache settings, `STRATA_BUILD_TESTS=ON`).

The loop kernel is byte-identical to the 9070 XT port; HIP needed no kernel changes. `--loop-adapter` refuses
`--batch` (single user only). Adapter: `/srv/LLM/Strata-data/adapters/looped-qwen38` (HF rev 6dd1db3e, SHA-256 verified).

## Results (single user, UD-IQ4_XS, 262K context, production flags minus batch/parking)

| | stock | loop binary, no adapter | loop T=2 |
|---|---|---|---|
| greedy output (3 prompts) | ref | identical | differs, coherent |
| prefill 7.7K | 2,947 tok/s | 2,936 | 1,360 |
| prefill 81K | 3,607 / 3,309 | 3,598 / 3,306 | 1,872 / 2,058 |
| decode short | 76-83 | 78-79 | 55-57 |
| decode at 81K | 85-87 | 85-87 | 57-64 |
| 11 reasoning problems | 11/11, 6,476 tok, 83 s | - | 11/11, 5,702 tok (-12%), 99 s |

MTP acceptance and expert-cache hit rate were unchanged by the adapter.

Per decode window: stock 24.1 ms (short) / 35.5 ms (reasoning); loop 34.8 / 48.5 ms.
`STRATA_VERIFY_DEVICE_HITS=1` (on-device hit planning, single slot) and `--pcie-frac 0.5 / 1.0` did not change
ms/window for stock or loop, so neither the host plan round trip nor the miss path is the decode bottleneck;
window time grows by ~0.5 ms per layer pass. Unresolved.

Loop prefill trace: the adapter's LoRA projections run as FP32 hipBLAS Sgemm, ~42.6K calls, ~17% of prefill time.
Moving them to BF16 WMMA and fusing q/k/v would recover ~3 s per 32K chunk; estimated ceiling ~2,400-2,600 tok/s.

## Why parked

Slower prefill (below the 3,200 tok/s floor) and decode, no batch/multi-user support, and on our quant the
token saving on short reasoning was only 12%, so end-to-end task time was worse. Worth revisiting only if a
hard-task eval (10K+ token reasoning) shows a large token cut, and after batch support exists.

`bench/` holds the scripts and result files (synthetic prompts only; configs with the API key are not included).
