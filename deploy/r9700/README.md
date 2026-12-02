# R9700 production (HomeGPU, AMD Radeon AI PRO R9700, gfx1201, 32 GB; 64 GB RAM)

Upstream release v0.2.23 (Linux Qwen engine 0.1.70) plus four opt-in local changes on branch `r9700-upstream-0.1.69`:

- `STRATA_SLOT_POOL=1`: N batch slots on N sessions (the main session is one of them). This frees one session's VRAM
  and pinned K/V, which is what lets 3 slots fit in 64 GB with every prefill-lent expert kept in RAM.
- `--conversation-disk DIR`: parks the conversation the main session gives up as a file (LRU, `--conversation-disk-gib`).
  Before a park it frees the outgoing conversation's prompt checkpoints; read-back streams the K/V into the session.
  Measured: 178K tokens parked in 1.6 s (2.8 GB) and read back in 1.8 s.
- `STRATA_HC_Q8=2` means the same as 1 (upstream already serves the hyper-connections as Q8_0 only on gfx12).
- `STRATA_FZ_PAIR` / `STRATA_FZ_ROUTE` / `STRATA_FZ_NOPCIE`: decode fusions (+9% / +5% / +3% at 1/2/3 streams in an A/B).

Runtime settings that matter: `"parallel": 3`, `--vram-reserve-mib 400`, `--conversation-cache-mib 0`,
`--conversation-spill-mib 0`, `--conversation-cache-min-free-mib 512`, `STRATA_ROUTE_TAIL_SKIP=7` (upstream's default
is off), `STRATA_RESIDENT_HEADROOM_GIB=2.5`, and the host sysctl `vm.compaction_proactiveness=0` (see `sysctl/`).

Measured 2026-11-30 (3 slots, vision on), combined decode tok/s: 1 stream 76-80, 2 streams 99-106, 3 streams 116-124
(the previous 0.1.43 production: 67.4 / 91.7 / 95.0). A 64K prompt read alone: 3,339-3,499 tok/s.

Files: `strata-unsloth-ud-iq4_xs.json` (api_key redacted), `systemd/50-upstream.conf` (user drop-in for
strata-r9700.service), `sysctl/60-strata-compaction.conf`, `BUILD.json`.
Rollback: remove the drop-in, `systemctl --user daemon-reload`, restart strata-r9700 (the 0.1.43 tree in
~/.local/opt/Strata is untouched).

2026-12-01: the park RAM floor is 512 MiB. A park needs ~129 MiB, and under load only ~0.6-0.97 GiB is free, so the
1024 MiB floor refused ~95% of parks (fixed-seed stress: 57 refused, 1 parked). At 512 MiB: 87 parked, 14 refused,
66 read back, 100 vs ~57 requests in 15 min. Idle-slot checkpoint trim (STRATA_IDLE_SLOT_CKPTS, 361ec04) and
--prompt-cache 3 were measured and left off: no slot held checkpoints at park time, so they freed nothing useful.
Production binary is 54714ca (the slot admission moves checkpoints instead of copying them: 1.3 ms vs 156 ms median).
