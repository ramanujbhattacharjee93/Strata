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

2026-12-02: the model is ISTA-DASLab's GSQ-RCO **IQ3_S** (Qwen3.8-Flash-Next-GSQ-RCO-GGUF, revision ed59f920; 3.50 bpw,
54.8 GB of weights + the 28.8 GB n-gram shard, both SHA-256 checked against setup.py's ISTA_FILES). Run args:
`--pack packs/gsq-rco-iq3_s --native <shard 1> --ple-gguf <shard 2>`, tokenizer from the pack (`tools/iq_pack.py --gguf
<shard 1>`). The config file name and `model_name` are unchanged so LiteLLM routes keep working.
Measured on production (3 slots, vision on), combined decode tok/s: 84.6 / 112.7 / 130.3 at 1/2/3 streams (UD-IQ4_XS:
76 / 99 / 116); 45K prompts 3,107-3,466 tok/s; lowest MemAvailable 13.7 GiB under the 3-stream test (was under 1 GiB);
0 stalls. 4 slots: 132.6 combined (no gain; decode is GPU-bound, ~0.42 ms of GPU work per layer pass), so 3 stay.
Published quality: matches or beats BF16 on AIME25 / GPQA-Diamond / LCB v6. IQ3_XXS was faster (91.6 / 116.9 / 134.0)
at 99.4% of BF16; IQ3_S was chosen for quality. The old UD-IQ4_XS is archived off-host (valhalla
/srv/data/llm-archive, SHA256SUMS); rollback = restore it and the config from Strata-up/backups/quant-switch-*.

2026-12-09 (later): `--kv-resident 8192` (was 20480). Each QSA layer keeps 8,192 cells in VRAM and the
whole K/V stays in pinned RAM (3.09 GiB per slot, unchanged); the engine's real floor is 4,096 (core/layer.cpp
qsa_kv_resident_min; the --help text still says 20480). The selection reads at most indexer top_k 2048 cells per row.
Same test as the quant A/B (3 x 64K prompts, 4K out, 3 slots): combined decode 115.6 vs 115.5 tok/s, 42.1 vs 41.5
ms/window, prefill 3,615 / 2,888 vs 3,638 / ~2,900 tok/s, KV block reads served from VRAM 97.6%, lowest MemAvailable
12.6 vs 11.8 GiB: equal speed. It frees ~0.14 GiB per slot session (0.80 -> 0.66 GiB), which went to the expert cache
(12,247 -> 12,475 slots). A 4-slot run at 8192 measured 117.2 tok/s combined (no throughput gain over 3 slots, ~29 vs
~38.5 tok/s per user, lowest MemAvailable 7.9 GiB), so production stays at 3 slots. Rollback: restore the config from
`backups/kv-resident-20261209T184234`.

2026-12-09: the model is Unsloth's **UD-IQ3_XXS** (Qwen3.8-Flash-Next-GGUF, revision d9620119, Dynamic v3.1; 4 shards,
83.6 GB incl. Unsloth's IQ4_NL n-gram table in shard 4; all SHA-256 checked against setup.py's UNSLOTH_V31_SHARDS). Run args:
`--pack packs/unsloth-ud-iq3_xxs --native <shard 1>` (no --ple-gguf: the engine finds shard 4), pack from `tools/iq_pack.py
--gguf <shard 1> --compat-bf16`. The autostart ExecStartPre now waits for shard 4. A/B against GSQ-RCO IQ3_S on this
host, same tests: 64K 1-stream prefill 3,656 vs 3,673 tok/s, decode 88-90 vs 90-91, 3x64K combined decode 115.8 vs
115.5 tok/s (41.5 ms/window both), lowest MemAvailable 12.0 vs 11.8 GiB, 0 crashes; i.e. equal speed. Chosen for quality:
Unsloth's published 12-benchmark recovery 99.9% vs 99.0% for GSQ IQ3_S. GSQ IQ3_S was deleted from HomeGPU (not archived);
rollback = re-download ISTA-DASLab IQ3_S rev ed59f920 + `iq_pack.py`, and restore the config from
`backups/quant-switch-20261209T160628`.

2026-12-02 (later): RAM conversation tier on: `--conversation-cache-mib 6144`, `--conversation-cache-min-free-mib 2048`
(the disk tier stays as overflow). The service's `MemoryMax=59G` (a `systemctl set-property` drop-in in
~/.config/systemd/user.control) was removed (`MemoryMax=infinity`; `MemorySwapMax=8G` stays): under any cgroup cap the
page cache fills the group to the cap and the engine credits back only inactive_file, so it saw ~1.6 GiB "available"
while the host had ~13 GiB, refusing parks. Measured: two ~7.6K-token conversations alternating park in 128-150 ms (RAM)
and come back in 36-38 ms (turn 0.4-1.1 s vs 3.3-3.7 s cold). The autostart drop-in's ExecStartPre now waits for the
IQ3_S shard 1 (it named the deleted UD-IQ4_XS file and timed out the start once).

2026-12-11: `--conversation-disk-rewrite-tokens 4096` (commit e5670a11, binary bin/strata-diskdelta; bin/strata is the
previous build, kept for rollback). Before it, every switch rewrote the outgoing conversation to the SSD on the request's
critical path: Dec 9-11, 1,113 disk parks wrote 688 GiB to the 970 EVO and blocked requests for 937 s (park wait p50 0.7 s,
p90 1.6 s). Synthetic check on production (67K-token chat, switches to 11K-token chats and back): a switch whose parked
copy is <= 4,096 tokens behind writes 0 GiB instead of 1.2 GiB, a new chat 1.0-1.1 s instead of 6.7 s cold; returns
restored from RAM in 130-150 ms; cold 67K prompts 3,090 (first after start) and 3,343 tok/s.
Rollback: restore backups/diskdelta-20261211T221120/strata-unsloth-ud-iq4_xs.json, restart strata-r9700.
Restart safety: the same evening a fresh process could not create GPU queues (even a 256 B hipMemsetAsync hung,
GPU 100% busy) while the old engine kept serving; amdgpu_gpu_recover did not clear it, a reboot did. Before stopping
Strata, run a minimal HIP stream-create probe while it still serves.

2026-12-12: binary bin/strata-diskckpt (795394a7), `--conversation-disk-rewrite-tokens 16384` and
`--conversation-disk-min-tokens 16384`. The first version matched only a parked file's whole token list, which a thinking
model's next turn never extends (the last reply is rendered without its thinking): on Dec 11, 54 parks wrote 27 GiB with
0 skips, 34 of them Hindsight one-shot calls of ~6.5K tokens that were never read back. Now the skip (and the superseded
check) also uses the file's saved checkpoint, counted only past the first user turn. Synthetic check with thinking on
(45K chat, 18K side chats sharing a system prompt): the 45K chat kept 3 times (0 GiB, 592-1,567 tokens behind), side
chats written separately, returns restored from RAM in 104-112 ms; cold 45K 3,110 tok/s (first after start), 67K 3,305.
Rollback: restore backups/diskckpt-20261212T115222/strata-unsloth-ud-iq4_xs.json (the previous bin/strata-diskdelta)
or backups/diskdelta-20261211T221120/ (bin/strata), then restart strata-r9700.

2026-12-12 (15:29): binary bin/strata-diskroot (babef72a), `--conversation-cache-slots 8` and
`--conversation-disk-share-root`. With 4 RAM slots Hindsight's one-shot calls cycled the parked conversations and new Hermes
chats read their ~19K-token start again (7 s; Dec 12 13:07 and 13:55). Now a parked file also keeps the chain's shortest
checkpoint (the system prompt) and a chat that matches a file only up to it borrows the file (it stays; pinned against the
outgoing park's eviction until read; a failed borrowed read drops it). Synthetic check: H1 evicted from RAM by 14 fillers,
then a new chat with the same 17.9K-token system prompt: "read 18748 tokens back in 899 ms (borrowed for its start: the
file stays)", 17,892 reused, 1.4 s instead of ~7 s; back to H1 restored from its own file (18,816 reused). Prefill, park time
excluded: 3,384-3,394 tok/s (67K), ~3,090 for the first large prompt after other load (same pattern on every build today).
Rollback: restore backups/diskroot-20261212T152842/strata-unsloth-ud-iq4_xs.json (bin/strata-diskckpt), restart.
