# RX 6800 (`gfx1030`) Notes: Qwen3.8-Flash-Next Gyro-M & Gyro-S

Measured runs and next steps for **Qwen3.8-Flash-Next (Gyro-M `TQ2_0` and Gyro-S `TQ1_0`)** on the **Radeon RX 6800 16 GB (`gfx1030`)** host. See [GYRO.md](GYRO.md) for the Gyro format overview and [NOTES_RX6800_QWEN4.md](NOTES_RX6800_QWEN4.md) / [NOTES_RX6800_NEXT_OPTIMIZATIONS.md](NOTES_RX6800_NEXT_OPTIMIZATIONS.md) for the sibling Qwen4 notes on the same machine.

---

## 1. Hardware, Build, and Model Context (2026-12-18)

- **GPU:** AMD Radeon RX 6800 16 GB (`gfx1030`, 60 CU, PCIe 4.0 x16, measured host-to-device probe `28.2 GB/s`, no matrix cores).
- **Host:** AMD Ryzen 7 3700X (8 physical cores / 16 logical, AVX2, no AVX-512), `31.2 GiB` RAM (`MemAvailable` `29.6 GiB` at engine start), NVMe drive `/mnt/nvme` (`2.50 GB/s` probe).
- **Binary:** `build-fn/strata` (`engine 0.1.80`, [CMakeCache](../build-fn/CMakeCache.txt) flags: `CMAKE_HIP_ARCHITECTURES=gfx1030`, `STRATA_GEOMETRY=flash_next`, `STRATA_AMD_COMMUNITY_TUNING=ON`, `STRATA_HIP_WAVE32_GFX103=ON`, `STRATA_HIP_WAVE32_KERNELS=OFF`).
- **Model & pack:** `Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf` (`91,965,774,272` bytes on `/mnt/nvme/gguf/`, `29.9 GiB` routed experts, Hadamard block 128), `gyro-gyro-m` pack (`1,416 MiB` loaded + `2,975.00 MiB` native projections + `644 MiB` `Q8_0` token embedding + `675,430,400` bytes native `Q8_0` head).
- **Drafter:** DFlash2 (`qwen3.8-flash-next-dflash2.q4_0-selq4.pack`, `688 MiB` VRAM + `443 MiB` reserved buffers, `106,299`-token draft head).
- **Runtime profile:** `launch-gyro-m-128k` (`~/.local/state/strata/launch/gyro-m-128k.json`, backup at `gyro-m-128k.json.before-opt`).

---

## 2. Baseline Bottlenecks Observed

With the initial `launch-gyro-m-128k` settings (`--kv int8 --kv-resident 32768 --prefill auto --spec 6 --mmap-experts --max-context 131072`, default `--vram-reserve-mib` `700`, auto `--conversation-cache-mib` `8192`, no `STRATA_ROCBLAS_TUNING`):

1. **RAM and storage streaming dominate decode:** `Gyro-M` has `29.9 GiB` of routed experts. On 16 GB VRAM, only `6,770 / 24,576` experts (`27.5%`, `8.23 GiB`) fit in the GPU cache; the remaining `21.7 GiB` stream through `--mmap-experts` from `/mnt/nvme` against `~25.4 GiB` of available OS page cache.
2. **File-tier waits took 42.5% of decode time:** On the 254-token Polish Fibonacci prompt (`12,418.6 ms` total decode), `decode waited 5279.3 ms in 6901 fetches` while reading `9,039.5 MB` from storage (`64.4%` GPU expert hit rate). Missed experts on CPU take `118–133 us` each (`9.4–11.1 GB/s`).
3. **Long-prompt memory pressure:** An earlier `01:03` run in `gyro-m-128k.engine.log` on `~18.9K`-token prompts showed `35,530 ms` and `40,400 ms` GPU driver pauses (`while Linux moved memory the GPU uses`) while `8,192 MiB` of RAM was reserved for parked conversations.
4. **Missing RX 6800 (`gfx1030`) prefill/decode switches:** `STRATA_ROCBLAS_TUNING` was unset, and RDNA2 opt-in switches (`STRATA_LFUSE`, `STRATA_FUSE_HITS`, `STRATA_HIP_ROUTE_PLAN`, `STRATA_GU_SUB16`) were not enabled in the profile.

---

## 3. Applied Configuration Optimization & Measured A/B Results (2026-12-18)

### Changes Applied to `launch-gyro-m-128k`

- **Args:** `--kv k8v4` (`816 B/cell` vs `int8` `1,056 B/cell`), `--kv-resident 20480` (down from `32768`, freeing VRAM and pinned RAM), `--prefill 4096` (down from `auto` `8192`, reducing scratch from `+809 MiB` to `+376 MiB`), `--vram-reserve-mib 512` (down from default `700`), `--conversation-cache-mib 2048` (down from auto `8192 MiB` to leave more RAM for the GGUF page cache), `--spec 4` (down from `6`).
- **Env:** added `STRATA_ROCBLAS_TUNING=/home/user/repos/Strata/terminal/tools/hip/gfx1030-rocblas-5.2.0.txt` (`182` rows, `149` matched for `gfx1030` on `rocBLAS 5.2.0.`), `STRATA_LFUSE=1`, `STRATA_FUSE_HITS=1`, `STRATA_HIP_ROUTE_PLAN=1`, `STRATA_GU_SUB16=1`.
- **Allocation result:** GPU expert cache rose from `6,770` (`8.23 GiB`) to **`7,079` slots (`8.61 GiB`, `+309` experts)**; startup time dropped from `22 s` to `18 s` (`686 MiB` VRAM free after load, `627 MiB` free after 8-token window graph capture).

### Measured Throughput (`http://127.0.0.1:8080/v1/chat/completions`, `temperature=0`)

| Case | Baseline (`before-opt`) | Optimized | Notes |
| --- | --- | --- | --- |
| **Startup self-test (`53` tok -> `1` tok)** | `11.3` prefill / `18.5` decode | **`37.4` prefill / `23.1` decode** | `decode waited`: `6567.7 ms` -> `2473.1 ms` |
| **Prompt 1: PL Fibonacci (`100` tok -> `253–254` tok)** | `27.3` prefill / `20.5` decode | **`36.4` prefill / `32.5` decode** | `+33%` prefill, **`+58.5%` decode**; `decode waited`: `5279.3 ms` -> `879.2 ms`; `OS read`: `9039.5 MB` -> `1234.7 MB`; DFlash2 `155/168` (`92.3%`) vs `156/173` (`90.2%`) |
| **Prompt 2: `17*23` + tool schema (`309` tok -> `53` tok)** | `47.4` prefill / `25.5` decode | **`60.9` prefill / `30.9` decode** | `+28.5%` prefill, **`+21.2%` decode**; GPU expert hit rate `69.3%` -> `70.3%`; DFlash2 `34/36` (`94.4%`); output `391` |
| **Prompt 3: Repeated-paragraph summary (`2,668` tok -> `128` tok)** | — | **`328.9` prefill / `26.4` decode** | `8,112.6 ms` prefill, `4,846.7 ms` decode, GPU expert hit rate `75.8%`, KV VRAM hit rate `99.07%`, DFlash2 `56/70` (`80.0%`), `0` GPU driver pauses |

*Note:* Prompt 1 and Prompt 2 in the optimized run were executed consecutively on a warm OS page cache after the self-test, whereas the baseline run was a fresh start followed by those same consecutive prompts.

---

## 4. Additional Configuration A/B & Long-Context Checks (2026-12-18)

Starting from the optimized base above (`--prefill 4096 --kv k8v4 --kv-resident 20480 --spec 4 --vram-reserve-mib 512`), each variable was tested with `bench_gyro.py` (`p1_fib` 100 tok -> ~250 tok, `p2_tool` 309 tok -> 32–53 tok, `p3_2k6` 2,668 tok -> 128 tok, and `p4_16k` 15,618 tok -> 9 tok needle `KRYPTON-4729`):

| Arm | Change vs previous | Cache slots | `p1_fib` PP / TG | `p2_tool` PP / TG | `p3_2k6` PP / TG | `p4_16k` PP / TG & notes |
| --- | --- | ---: | --- | --- | --- | --- |
| **Opt Base** | `--prefill 4096 --kv k8v4 --kv-resident 20480 --spec 4 --vram-reserve-mib 512 --conversation-cache-mib 2048` | `7,079` | `36.4 / 32.5` | `60.9 / 30.9` | `328.9 / 26.4` | — |
| **Arm A** | `--conversation-cache-mib 0 --prefill 2048` | `7,085` | `33.9 / 27.3` | `68.0 / 27.3` | `37.6 / 11.3` | `2048` split `2,668` tok into 2 chunks (`69.8 GB` vs `46.5 GB` reads) + `65.2 s` KFD pause |
| **Arm B** | `--conversation-cache-mib 0 --prefill 4096` | `7,085` | `34.3 / 29.4` | `68.8 / 29.7` | **`386.9 / 29.3`** | **`465.4 / 17.5`**, needle `KRYPTON-4729` found, `0` KFD pauses |
| **Arm C** | Arm B + `--kv q4_0` | `7,130` | `34.2 / 30.9` | `60.2 / 30.0` | `362.2 / 27.3` | `+51` slots (`0.84 GiB` pinned KV), slightly slower on `2.6K` than `k8v4` |
| **Arm D** | Arm B + `--spec 3` | `7,085` | `33.7 / 28.6` | `66.0 / 28.7` | `380.1 / 29.6` | Slightly slower than `--spec 4` on short prompts |
| **Arm E** | Arm B without `STRATA_DENSE_I8_SKIP_K=6144` | `7,085` | `33.1 / 27.9` | `61.0 / 29.9` | **STALL (HTTP 503)** | `p3_2k6` stalled >60 s in prompt chunk layer 23 (`dense_i8` `K=6144`); **`SKIP_K=6144` is mandatory** |

---

## 5. `flash_next` `rocBLAS` Tuning Table (`gfx1030`, `rocBLAS 5.2.0.`)

### Finding: Old Table Matched 0 `flash_next` Shapes

Running `STRATA_ROCBLAS_VERBOSE=1` on `p3_2k6` showed **`tuned_launches=0`**: [gfx1030-rocblas-5.2.0.txt](../terminal/tools/hip/gfx1030-rocblas-5.2.0.txt) contains only Qwen4 (`K=2048`) shapes. The actual FP16 `rocBLAS` calls executed by `Gyro-M` (`flash_next` with `STRATA_DENSE_I8=1` and `STRATA_DENSE_I8_SKIP_K=6144`) on `p3_2k6` were:

- **`N=1280 K=2560 ldy=1280` (`770` calls/request, `T=1..2392`, median `393`):** routed-expert gate/up projections.
- **`N=2560 K=640 ldy=2560` (`770` calls/request):** routed-expert down projections.
- **`N=2560 K=6144 ldy=2560` (`1` call/layer):** dense projection kept on FP16 by `STRATA_DENSE_I8_SKIP_K=6144`.
- **`N=48 K=2560 ldy=96`, `N=4 K=10240 ldy=4`, `N=1 K=2560 ldy=1`:** small/strided dense projections.

### Generated Table & Measured Speedup

Built `build-fn/tune_rocblas` from [tune_rocblas.cpp](../terminal/tools/hip/tune_rocblas.cpp) and tuned the routed-expert shapes (`T=1..4096`), active FP16 dense shapes (`T=32..4096`), and `T < 128` tail fallbacks (`T=32,64,96`) into [gfx1030-rocblas-5.2.0-flash-next.txt](../terminal/tools/hip/gfx1030-rocblas-5.2.0-flash-next.txt) (`94` rows, `89` with faster solutions):

- `N=1280 K=2560`: **`2.25x–7.14x`** speedup across `T=1..1536` (`0.1148` vs `0.4034 ms` at `T=256`, `0.2166` vs `1.5460 ms` at `T=768`). Added an explicit `T=2` row (`-1086328408`, `2.28x`) after observing that `T=1`'s `solution=-9` returned `rocblas_status_not_implemented` (`status 11`) for `T=3` (`0` refusals after adding `T=2`).
- `N=2560 K=640`: **`1.04x–2.13x`** across `T=1..3072`.
- `N=2560 K=6144`: **`1.12x–5.03x`** across `T=32..1024`.

| Run (Arm B + `flash_next` `rocBLAS` table) | `--vram-reserve-mib` | Slots | `p1_fib` PP / TG | `p2_tool` PP / TG | `p3_2k6` PP / TG | `p4_16k` PP / TG & KFD pauses |
| --- | ---: | ---: | --- | --- | --- | --- |
| **Arm B (old Qwen4 table, 0 hits)** | `512` | `7,085` | `34.3 / 29.4` | `68.8 / 29.7` | `386.9 / 29.3` | `465.4 / 17.5` (`33.6 s`, `0` pauses) |
| **Arm B + `flash-next` table (initial)** | `512` | `7,085` | `33.8 / 21.0` | `40.4 / 25.9` | `374.9 / 30.0` | **`628.5 / 27.8`** (`24.8 s`, `0` pauses on 16K; `0.16–1.88 s` on short) |
| **Arm B + `flash-next` table (`T=2` fix)** | `512` | `7,085` | `33.6 / 20.1` | `61.8 / 29.5` | `84.5 / 28.0` (`25.1 s` pause) | `449.8 / 25.3` (`10.0 s` pause; `24.7 s` net = `632 tok/s`) |
| **Arm B + `flash-next` table (kept)** | `700` | `6,934` | `32.3 / 18.0` | `35.8 / 22.7` | `210.8 / 27.3` (`5.1 s` pause) | **`620.2 / 25.3`** (`25.2 s`, `0.45 s` pause; `876 MiB` free VRAM) |

Long-prompt (`15,618`-token) prefill improved from **`465.4 tok/s`** to **`620.2–628.5 tok/s`** (**+33–35%**), while short-prompt PP/TG remains dominated by cold OS page-cache fetches (`2–8 s` of storage I/O and occasional KFD page migrations). `--vram-reserve-mib 700` is kept in the active profile because leaving `876 MiB` free VRAM kept 16K KFD pauses to `451 ms` (vs up to `10–25 s` at `512 MiB`).

---

---

## 6. Prefill Phase Profile (`STRATA_PREFILL_TIMING=1`, 2026-12-18)

Measured on `p4_16k` (`15,611` prefill tokens, `4` chunks of `~3,903` tokens each) and `p3_2k6` (`2,663` tokens) with `STRATA_PREFILL_TIMING=1`:

| Stage (`p4_16k`, `15,611` tok) | Baseline (`host` off) | `+ STRATA_AUX_CPUS=8-15` | `+ STRATA_STAGER_SSD=0` | Share |
| --- | ---: | ---: | ---: | ---: |
| **GPU timeline / wall** | `27,887 / 27,925 ms` | `28,959 / 28,998 ms` (`3.1 s` KFD pause) | `28,381 / 28,421 ms` (`1.9 s` KFD pause) | `100%` |
| **`host staging` (`iss_ms`)** | `32,541 ms` | `29,565 ms` | `35,426 ms` | host |
| **`gemm gate/up`** | `7,797 ms` | `8,036 ms` | `7,899 ms` | `27.7–28.0%` |
| **`gemm down` (incl. `wait_issued` idle gap)** | `7,980 ms` | `7,548 ms` | `7,158 ms` | `25.2–28.6%` |
| **`dequant` (`TQ2_T -> FP16`)** | `2,553 ms` | `2,732 ms` | `2,929 ms` | `9.2–10.3%` |
| **`qsa attn`** | `2,473 ms` | `2,450 ms` | `2,429 ms` | `8.5–8.9%` |
| **`gdn` (proj + rec + out + conv)** | `2,767 ms` | `3,014 ms` | `2,875 ms` | `9.9–10.4%` |
| **`hc` (read + write + down/up/inj/mix)** | `1,421 ms` | `1,735 ms` | `1,510 ms` | `5.1–6.0%` |
| **`qsa proj + select + indexer`** | `1,064 ms` | `1,323 ms` | `1,017 ms` | `3.6–4.6%` |
| **`wait copy` + `gather` + `host grouping`** | `1,172 ms` | `1,255 ms` | `1,933 ms` | `4.2–6.8%` |

Key findings from the profile and [prefill.cpp](../engine/src/prefill/prefill.cpp):

1. **MoE expert compute (`dequant + gate/up + down`) is `63–66%` (`~18.3 s`) of the 15.6K prefill.** On `gfx1030`, `Gyro-M` runs [lines 8390–8418](../engine/src/prefill/prefill.cpp#L8390-L8418) one expert at a time (`~76` rows/expert at `3,903` chunk tokens across `48 * 512 = 24,576` experts/chunk), yielding only `~4.7 TFLOPS` FP16 on a `33.5 TFLOPS` card (`gemm gate/up` + `gemm down`).
2. **`host staging` (`29.6–32.5 s` for `~104 GB` streamed) exceeds or matches the GPU timeline.** All `32` `strata-stage` threads inherit `cpu0` affinity when `aux_cpus` is off at start; setting `STRATA_AUX_CPUS=8-15` cut `p3_2k6` `host staging` from `21,964 ms` to `10,729 ms` (`host grouping` `2,465 ms` -> `60 ms`, `p3_2k6` `106.3` -> `221.0 tok/s`). Whenever `issuer` waits in `m.stager->wait(en.job)`, [wait_issued(k)](../engine/src/prefill/prefill.cpp#L8509) stalls before `pt.mark(kPfWaitCopy, cs)`, charging GPU idle time onto `gemm down` (which has half the FLOPs of `gate/up` yet recorded `7.16–7.98 s`).
3. **`STRATA_STAGER_SSD=0` (4 threads, ring 16, batch 1) regressed `host staging` (`35,426 ms` vs `29,565 ms`)** because `5–8 GB` of storage page faults still occurred on `p3_2k6`/`p4_16k`.
4. **Why `native_expert_i8` (`67 TOPS` `v_dot4`) is skipped:** [i8_expert.cuh](../engine/src/kernels/cuda/i8_expert.cuh#L58-L73) supports `i-quants`, `K-quants`, `Q2_0`, and `Q8_0`, but not trellis types (`144..146`) or Hadamard-folded activations, while [fused_tq_hip.hpp](../engine/include/strata/prefill/fused_tq_hip.hpp) targets WMMA (`gfx11`/`gfx12`).

### Stager & File-Tier Flag A/B Results (`2026-12-18`)

| Variant (on `STRATA_AUX_CPUS=8-15` + `flash_next` rocBLAS table) | `p1_fib` PP / TG | `p2_tool` PP / TG | `p3_2k6` PP / TG | `p4_16k` PP / TG & `host staging` / faults |
| --- | --- | --- | --- | --- |
| **`STRATA_PREFILL_ROUTED_STREAM=1` + `TIMING=1`** | — | — | `190.7 / 16.7` | `516.8 / 23.4` (`4.9 s` KFD pause; `host staging` `19,335 ms`, `1,435` faults) |
| **`+ STRATA_IO_PREFETCH=0` + `TIMING=1`** | — | — | `139.7 / 9.7` | `413.9 / 21.3` (`2.23M` major faults -> **rejected**) |
| **`+ STRATA_PROMPT_DIRECT=1` + `TIMING=1`** | — | — | `169.7 / 25.6` | `569.1 / 23.0` (`1.69 s` KFD pause; `host staging` `17,132 ms`; no `experts.bin`) |
| **`STRATA_AUX_CPUS=8-15 + ROUTED_STREAM=1` (clean, kept)** | **`42.5 / 24.0`** | `39.1 / 22.1` | **`373.5 / 26.1`** | **`685.7 / 22.6`** (`22.78 s`, `0.22 s` KFD pause, `KRYPTON-4729` found) |

Keeping `STRATA_AUX_CPUS=8-15` + `STRATA_PREFILL_ROUTED_STREAM=1` in [gyro-m-128k.json](file:///home/user/.local/state/strata/launch/gyro-m-128k.json) moves `host staging` below the GPU wall time (`17–19 s < 22.8 s`), pushing `15.6K` prefill from the earlier **`620.2 tok/s`** to **`685.7 tok/s`** (**+47.3%** over the `465.4 tok/s` pre-table baseline).

---

## 7. Opt-In `TQ2_T` + Hadamard `native_expert_i8` Prefill (`STRATA_EXPERT_I8_TQ=1`)

Implemented `TQ2_T` (`144`) weight decoding (shared-memory `tq_lut_i8` + `TQ_LUT_I8_SCALE`) and `had_block > 0` (`128`) support inside the grouped `v_dot4_i32_i8` prefill path, gated behind **`STRATA_EXPERT_I8_TQ=1`** so the unset default path remains unchanged:

- **Kernel & prefill files updated:** [i8_expert.cuh](../engine/src/kernels/cuda/i8_expert.cuh), [iq_kernels.cu](../engine/src/kernels/cuda/iq_kernels.cu), [iq_kernels.hpp](../engine/include/strata/kernels/iq_kernels.hpp), [i8_group.hpp](../engine/include/strata/prefill/i8_group.hpp), [prefill.cpp](../engine/src/prefill/prefill.cpp), [stubs_i8.cpp](../engine/metal/src/engine/stubs_i8.cpp), and [native_i8_parity.cpp](../engine/src/kernels/native_i8_parity.cpp).
- **How Hadamard folding works in `i8`:** For `had_block == 128`, a wave32 register-butterfly kernel (`i8_had128_quantize_kernel`, zero LDS/barriers) fuses `FWHT-128` + `q8_1` quantization: in [prefill.cpp](../engine/src/prefill/prefill.cpp) it reads `mixed` directly into `m.fr_xq` (skipping `m.Xr` when `!use_mmq && !fz_staged`), and inside `native_expert_i8` ([iq_kernels.cu](../engine/src/kernels/cuda/iq_kernels.cu)) the gate/up kernel writes FP32 SwiGLU into unused `m.GU` space (`h_out`), which `native_expert_i8_hadamard_quantize` rotates and quantizes into `hq` before `down` (non-128 blocks keep `hadamard_rows` + `native_expert_i8_quantize`).
- **Coverage (`STRATA_I8_COUNT=1`):** `48 of 48` layers and `100.00%` of routed entries (`1,873,440 / 1,873,440` per `3,903`-token chunk; `1,278,240 / 1,278,240` on `p3_2k6`) ran through `native_expert_i8` (with `44/48` layers using the `few-rows` grouped fallback at `95` prompt tokens).

### `Gyro-M` Benchmark Progression & Timing (`2026-12-18`)

| Variant (on `launch-gyro-m-128k`, `gfx1030`) | `p1_fib` PP / TG | `p2_tool` PP / TG | `p3_2k6` PP / TG | `p4_16k` PP / TG & notes |
| --- | --- | --- | --- | --- |
| **Baseline (`v0.1.77` + tuned flags + old table)** | `34.3 / 29.4` | `68.8 / 29.7` | `386.9 / 29.3` | `465.4 / 17.5` (`33.56 s`, `0` pauses) |
| **`+ flash_next` `rocBLAS` table + `AUX_CPUS` + `ROUTED_STREAM`** | **`42.5 / 24.0`** | `39.1 / 22.1` | `373.5 / 26.1` | `685.7 / 22.6` (`22.78 s`, `0.22 s` KFD pause) |
| **`+ STRATA_EXPERT_I8_TQ=1` (`TIMING=1` + `I8_COUNT=1`)** | `50.6 / 21.1` | `40.8 / 21.3` | `285.6 / 29.3` (`4.65 s` pause) | `822.6 / 23.0` (`18.99 s`, `0.76 s` pause; GPU `18.53 s`, host `15.84 s`) |
| **`+ STRATA_EXPERT_I8_TQ=1` (`--prefill 4096`, cold / warm)** | `51.0 / 18.3` | `47.8 / 23.3` | **`687.5 / 32.4`** (`3.88 s`, `0.88 s` pause) | **`867.8 / 19.7`** (`18.00 s`, `0` pauses) |
| **`+ --prefill 6144` (cold / warm)** | — | — | `367.1 -> 683.8 / 39.1` (`3.90 s`, `0.14 s` pause) | `674.0 ->` **`953.9 / 25.4`** (`16.37 s`, `0.24 s` pause) |
| **`+ --prefill 8192` (`tm=8` default, warm)** | — | — | `324.4 -> 608.2 / 36.6` (`4.39 s`) | `749.8 ->` **`1,018.8 / 26.9`** (`15.33 s`, `0.16 s` pause) |
| **`+ --prefill 8192` + `STRATA_I8_TM=4` (warm)** | — | — | `587.2 / 30.8` (`4.54 s`) | `913.3 / 29.7` (`17.10 s`, `1.51 s` pause) |
| **`+ --prefill 8192` + `STRATA_I8_TM=2` (warm)** | — | — | `596.7 / 31.5` (`4.47 s`) | `933.9 / 28.0` (`16.72 s`, `0.21 s` pause) |
| **`+ --prefill 8192` without `SKIP_K=6144` (cold / warm)** | **`62.9 / 19.1`** | **`92.8 / 18.1`** | **`590.3 -> 709.0 / 39.4`** (`3.76 s`) | `816.3 ->` **`1,095.1 / 29.8`** (`14.26 s`, `0.23 s` pause, `KRYPTON-4729`) |
| **`+ --prefill 12288` without `SKIP_K=6144` (warm)** | — | — | `270.8 -> 670.7 / 37.7` (`3.98 s`) | `829.0 ->` **`1,100.2 / 25.2`** (`14.20 s`, `0.20 s` pause) |
| **`+ fused wave32 i8_had128_quantize` (`--prefill 8192`, kept)** | `57.1 / 21.6` | **`102.4 / 20.3`** (`391`) | **`717.1 / 39.1`** (`3.72 s`, `0.28 s` pause) | **`1,083.9 / 27.8`** (`14.41 s`, `0.44 s` pause -> `13.97 s` / `1,118 tok/s` net) |

### `32K` & `64K` Needle Retrieval (`launch-gyro-m-128k`, `--prefill 8192`, without `SKIP_K=6144`)

| Prompt | Tokens | Prefill speed / wall | KFD pause | Decode speed | Needle recall |
| --- | ---: | ---: | ---: | ---: | --- |
| **`n32k`** | `31,378` | `878.5 tok/s` (`35,716 ms`, `~1,025 tok/s` net) | `5,102 ms` | `20.0 tok/s` (`5/9` draft) | **`True`** (`'NEBULA-9184'`) |
| **`n64k`** | `62,698` | **`1,097.7 tok/s`** (`57,119 ms`) | `370 ms` | `21.6 tok/s` (`4/7` draft) | **`True`** (`'COBALT-6352'`) |

Key takeaways and PP ceiling on `RX 6800`:

1. **Chunk-size sweep (`--prefill 4096 -> 6144 -> 8192 -> 12288`):** Increasing `--prefill` to `8192` dropped `host staging` (`15,611` tokens) from `15,836 ms` to **`3,196 ms`** (`STRATA_PREFILL_TIMING=1`), shifting the bottleneck back to GPU compute (`14,374 ms`: `gemm gate/up` `4,156 ms` [`28.9%`], `gdn` `2,586 ms` [`18.0%`], `qsa attn` `2,476 ms` [`17.2%`], `hc` `1,399 ms` [`9.7%`], `wait copy` `1,092 ms` [`7.6%`], `dequant` host enqueue `828 ms` [`5.8%`]). `--prefill 12288` (`1,100.2 tok/s`) matched `--prefill 8192` (`1,095.1 tok/s`) since both split `15.6K` into 2 chunks, so `8192` was kept to leave more cache slots for short prompts and decode.
2. **Tile sweep & fused Hadamard quantize:** Default `tm=8` (`55.8 KB` LDS) beat `tm=4` (`913.3 tok/s`) and `tm=2` (`933.9 tok/s`). Adding `i8_had128_quantize_kernel` eliminated the `hadamard_rows + i8_quantize_kernel` double pass (`p2_tool 102.4 tok/s`, warm `p3_2k6 717.1 tok/s`, warm `p4_16k 1,083.9 tok/s` / `13.97 s` net = `1,118 tok/s`).
3. **`K=6144` in `dense_i8.cu` (`STRATA_DENSE_I8_SKIP_K=6144` removed):** With `--vram-reserve-mib 700` preventing KFD VM thrash pauses, removing `SKIP_K=6144` no longer stalled and lifted warm `15.6K` PP from `1,018.8` to `1,095.1 tok/s`. Diagnostic `STRATA_DENSE_I8_CHECK=16` measured `dense i8 check #7 (N=2560 K=6144)` at `rel_l2 1.572e-02`, `max_rel 2.467e-02`, `nonfinite 0`; `STRATA_DENSE_I8_CLIP=1` only shifted it to `1.538e-02` / `2.205e-02` while disabling `v3` quantization (rejected). Both `32K` and `64K` needle tests retrieved exact keys without `SKIP_K=6144`.
4. **`Gyro-S` note:** `Gyro-S` (`27.6 GB` total memory, `TQK6`/`TQK7`) reduces host/disk footprint (helping TG/faults), but `TQK6` (`145`) and `TQK7` (`146`) are not yet implemented in `i8_expert.cuh`, so `Gyro-S` would currently fall back to the FP16 dequant+rocBLAS path in PP.

### `Gyro-M` Decode Profiling & Tuning (`2026-12-18`)

Notice why RX 6800 (`gfx1030`, PCI ID `0x73bf`) previously missed several RDNA2 decode optimizations: `rdna23_match_props` only matched `Rx6700Xt` (`0x73df`) and `Rx7900Xt` (`0x744c`), returning `Rdna23Card::None` on RX 6800 so `STRATA_ADAPT_OVERLAP=1`, `STRATA_FUSE_WAIT=1`, `STRATA_GDN_SPLIT=1`, etc. stayed off by default. In addition, both `tq_stage_on()` and `tq_sub8_on()` disabled staged trellis lookup (`tq_lut_i8`) and 8-lane trellis rows on HIP builds, and DFlash2 fell back to conservative `--draft-conf 0.8`.

#### A/B Results (`launch-gyro-m-128k`, `bench_gyro.py`)

| Configuration (`gfx1030`, `TQ2_T`) | `p1_fib` TG (`256` tok) | `p2_tool` TG (`53` tok) | `p3_2k6` TG (`128` tok) | Notes / Window breakdown (`STRATA_VERIFY_PROFILE=1`) |
| --- | ---: | ---: | ---: | --- |
| **Baseline (`0.1.80`, `--draft-conf 0.8`)** | `35.2 tok/s` | `31.7 tok/s` | `25.4 tok/s` | `63.98 ms/win` (`2.25 tok/win`, `139/143` draft); GPU `57.09 ms`: `waitCPU 25.40`, `q8/mk_gdn 7.88`, `VRAM hits 6.77`, `plan+bell 3.99` |
| **`+ TQ_STAGE=1` + RDNA2 decode switches** | **`40.7 tok/s`** | `22.2 tok/s` (`p2` cold) | **`29.6 tok/s`** | `56.09 ms/win` (`2.29 tok/win`, `144/147` draft); `VRAM hits 5.58 ms` (`18.86` hits = `-22%` per hit vs baseline), `waitCPU 19.11 ms` (`81.5%` hit) |
| **`+ TQ_SUB8=1` (opt-in HIP 8-lane `gu`+`down`)** | `37.3 tok/s` (cold) / `39.9` (reused) | `29.8–30.2 tok/s` | **`30.2 tok/s`** | Bitwise identical (`native_grouped_parity` 0 failures); `p3_2k6`: `VRAM hits 4.85 ms` (`56.86 ms` GPU, `65.16 ms/win`) |
| **`+ --spec 6 --draft-conf 0.55` (kept, w/ profile)** | **`40.9 tok/s`** (cold prompt) | **`31.4 tok/s`** | **`31.6 tok/s`** | `72.77 ms/win` (`avg T 3.21`, **`2.98 tok/win`**, `168/188` = `89.4%` accept; `p3`: `71/94`) |
| **`--spec 6 --draft-conf 0.55` (clean, no profile)** | **`45.3 tok/s`** (warm ckpt) / `31.2` (post-16k) | — | `26.1 tok/s` (`p4`: `KRYPTON-4729`) | Clean `p4_16k` evicted page cache (`3.62 s` KFD pause), after which steady-state warm `p1_fib` hit `45.3 tok/s` (`164/179`) |
| **`+ tq_load_sub8` + `MK=0` + `DPP=1` + `IO_PF_GATE=0` + `--vram-reserve-mib 1024` (clean final)** | **`43.4 tok/s`** (warm ckpt) | `14.6 tok/s` (`391`; `4.85 s` KFD pause) | **`23.2 tok/s`** (`p4`: `968.0 tok/s` PP, `24.9` TG, `KRYPTON-4729`) | `p1_fib`: `164/186` drafts, `80.0%` hit, `0 ms` GPU pause; `p4_16k`: `15618` tokens in `16.13 s` (`~1073 tok/s` net excl. `1.57 s` KFD pause); profiled `Batch 7C/7E` hit `42.5 / 41.1 tok/s` (`66.86–68.63 ms/win`) and cut GDN dense from `9.91` (`MK=1`) to `7.23–7.32 ms/win` (`-26%`) |
| *Rejected: `STRATA_RDNA_Q80_DPP=2` (2 rows/wave)* | `34.6 tok/s` (`p1` post-`2k6`) | `21.9 tok/s` | `24.0 tok/s` | `q8_gemv_bench` showed `-2%` at `1–4` cols but a heavy register-spill cliff at `6` cols (`GDN qkv`: `69.4 -> 102.7 us`, `gate`: `45.2 -> 70.2 us`, `head`: `1736.8 -> 2125.3 us`) |
| *Rejected: `native_gu_tq_sub8_kernel` (`s_xq` LDS + `rowch=4`)* | — | — | — | Shrinking gate/up grid `40 -> 10` blocks/group hurt CU occupancy (`VRAM hits`: `6.33 -> 7.04 ms/win`, `0.255 -> 0.277 ms/hit`) |
| *Rejected: `STRATA_COLD_OVERLAP=0`* | `30.3 tok/s` (warm) | `13.0 tok/s` | `14.0 tok/s` | Disabling background mmap page-cache reads serialized `jobs` (`71.8–148.7 ms/win`) |
| *Rejected: `--pool-workers 14 --pool-affinity all`* | `36.2 tok/s` (warm) | `10.2 tok/s` | `12.4 tok/s` | SMT contention + fighting `STRATA_AUX_CPUS=8-15` I/O threads |
| *Rejected: `--spec 6 --draft-conf 0.35`* | `37.4 tok/s` | `17.2 tok/s` | `24.5 tok/s` | Tail drafts (`avg T 3.92`, `76/132` on `p3`) fanned out misses (`CPU 40.02 ms`, `jobs 11.77 ms`, `88.38 ms/win`) |
| *Rejected: `STRATA_HC_Q8=1` + `DEVICE_HITS=1`* | corrupted output | `16.1 tok/s` | `37.5 tok/s` | Uncalibrated `Q8_0` HC projections degraded Polish CoT into a `1-2-3-4...` counting loop (`198/201` bogus accepts) |
| *Rejected: `STRATA_MMAP_PCIE=1` (bounce DMA)* | `34.8 tok/s` | `25.2 tok/s` | `21.0 tok/s` | Assembling 3 disjoint GGUF slices + pinned bounce serialized `plan` (`0.1 -> 21.6 ms`), `waitA` (`16.5 ms`), and `waitB` (`10.6 ms`), wiping out the `-10 ms` CPU saving |

#### Code & Switch Summary for Decode

- **`engine/src/kernels/cuda/iq_kernels.cu` (`tq_sub8_on()`, `tq_load_sub8()`, `split_load_sub8()`):**
  - Enabled opt-in `STRATA_TQ_SUB8=1` on HIP builds (default remains off so behavior without the env var is unchanged), switching `TQ2_T` (`144`) gate/up to `row_dot_160_sub8` (`32` rows per 256-thread block, wave32 DPP `subwarp_sum<8>`) with staged `4 KB` LDS `tq_lut_i8`, alongside `native_down_multi_kernel<144, true, true>`.
  - Added `tq_load_sub8` / `split_load_sub8` for staged `TQ2_T` on HIP: replaces per-lane 16-bit+8-bit overlapping reads with a single `uint32_t __attribute__((aligned(2)))` load plus intra-8-lane `__shfl_sync` for the trailing overlap byte. On `./build-fn/tq_pascal_bench --bench` (`16` groups of `TQ2_T/TQ2_T`), this improved bandwidth from `161 -> 198 GB/s` (`m=1`, `129.7 -> 105.3 us`), `98 -> 164 GB/s` (`m=4`, `213.7 -> 127.2 us`), and `56 -> 95 GB/s` (`m=8`, `372.0 -> 218.8 us`) with bit-identical `SUM` checksums (`41a6509bb0c0d514`, `7124400426add74e`, `0 failures`). `STRATA_TQ_ROWCH` A/B confirmed the default `4` beats `2` (`106.9 us`) and `1` (`110.7 us`).
- **`STRATA_MEGAKERNEL=0` + `STRATA_RDNA_Q80_DPP=1`:**
  - Disabling the GDN dense megakernel (`mk_gdn_dense`) in favor of separate `rdna_q80_dpp_mmvq` GEMVs + `conv`/`ab`/`rec` cut GDN dense stages from `9.91 ms/win` to `7.23–8.18 ms/win` (`-18%` to `-27%`), and `q8_gemv_bench` measured `DPP=1` at `386–497 GB/s` across `1–6` columns.
- **File tier & VRAM balance (`--vram-reserve-mib 1024`, `STRATA_IO_PF_GATE=0`):**
  - On this `16 GiB` desktop GPU (`563 MiB` physical free under `--vram-reserve-mib 700`), bumping `--vram-reserve-mib` to `1024` (`884 MiB` free) eliminated KFD memory-move pauses on `p1_fib` (`42.5–43.4 tok/s`). Keeping `STRATA_IO_PF_GATE=0` prevents short-prompt warmups (`<25%` read-ahead hit ratio) from locking out decode read-ahead on subsequent longer prompts (`p3_2k6`: `14.3 -> 20.5 tok/s`).

---

## 8. Gyro-S (`TQ1_0`: `TQK6` / `TQK7`) on 31.2 GiB RAM + RX 6800 (`2026-12-18`)

On this `31.2 GiB` host, `Gyro-M` (`29.9 GiB` experts) left `21.7 GiB` outside VRAM and evicted the Linux page cache on longer prompts (`p2_tool`/`p3_2k6`/`p4_16k`), causing multi-second KFD pauses (`1.57–4.85 s`) and major page faults. Switching to **`Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf`** (`58,487,015,808` bytes on `/mnt/nvme/gguf/`, `25,794,969,600` bytes = `24.02 GiB` routed experts, `1,049,600` B per expert across `TQK6` `145` gate/up and `TQK7` `146` down, Hadamard block `128`, `gyro-gyro-s` pack `1.5 GiB`) lets the GPU cache hold **`9,340–9,513` slots (`9.13–9.30 GiB`, `38–39%` of experts)** while the remaining `14.7–14.9 GiB` fit cleanly inside Linux's page cache with `0` major faults.

### Code Changes for `Gyro-S` & Small `Q8_0` Matrices

- **`engine/src/kernels/cuda/i8_expert.cuh` + `iq_kernels.cu` (`TQK6` `145` & `TQK7` `146` in `native_expert_i8`):**
  - Extended `STRATA_EXPERT_I8_TQ=1` (`native_expert_i8_tq_enabled()`) to cover `TQK6` (`145`, `26` B/128 vals) and `TQK7` (`146`, `30` B/128 vals) across `i8_block_bytes`, `i8_offs`, `i8_load`, `i8_load_bp`, `i8_pack`, `i8_convert`, `i8_launch`, and `native_expert_i8_supported`. Unset behavior stays unchanged.
- **`engine/src/kernels/cuda/rdna_mmvq.cu` (`rdna_q80_dpp_mmvq` `n_out < 512` threshold):**
  - Under `STRATA_RDNA_Q80_DPP=1`, narrow matrices (`n_out < 512`, such as `HC down 10240->320` at `40` CTAs on 60 CUs) fall back to the multi-row `small_mmvq` kernel (`9.2 / 10.0 / 11.2 us` at `3 / 4 / 6` cols vs `13.4 / 14.2 / 14.7 us` on `rdna_q80_dpp_kernel` in `q8_gemv_bench`). Note: extending `tq_load_sub8` dynamic-lane `__shfl_sync` to `TQK6`/`TQK7` regressed `tq_pascal_bench` (`104.9 -> 170.4 us` at `m=1`, `215.3 -> 1107.5 us` at `m=8`), so `tq_load_sub8` stays specialized for `TY == 144` (`TQ2_T`) while `145`/`146` already benefit from `row_dot_160_sub8` / `row_dot_40_sub8` + staged `4 KB` LDS (`130.5 -> 104.4 us` at `m=1`).

### Measured Results (`launch-gyro-s-128k`, `bench_gyro.py`)

| Configuration (`gfx1030`, `TQK6`/`TQK7`) | `p1_fib` warm ckpt | `p1_fib` full / post-16k | `p2_tool` (`391`) | `p3_2k6` | `p4_16k` (`KRYPTON-4729`) | Notes / Profile Breakdown |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`Batch S1`: reserve `1024`, `--spec 6 --draft-conf 0.55` (profiled)** | `54.9 tok/s` | `54.4 tok/s` (`122.8` PP) | `43.5 tok/s` (`128.1` PP) | `39.5 tok/s` (`801.0` PP) | **`1,179.6 tok/s`** PP (`28.3` TG) | `9,340` slots (`9.13 GiB`), **`0` major faults**, `0 ms` KFD pause; `p1` (`64.02 ms/win`): `CPU 27.98`, `jobs 1.07`, `waitCPU 21.42`, `VRAM hits 7.30` (`83.4%` hit) |
| **`Batch S2`: `+ DOORBELL_STORE=1`, `EXP_MODE=9`, `STAGE_GRID_MMVQ=1`, `DPP n_out>=512` (profiled)** | `53.5 tok/s` | **`57.8 tok/s`** (`119.0` PP) | `43.3 tok/s` (`175.7` PP) | `37.2 tok/s` (`815.6` PP) | **`1,182.9 tok/s`** PP (`28.2` TG) | `0` major faults, `0 ms` KFD pause; `p1` (`64.17 ms/win`, `3.71 tok/win`): `168/178` drafts, `84.4%` hit; `plan+bell` `-0.07` to `-0.11 ms/win` |
| **`Batch S3`: reserve `850`, `--spec 7 --draft-conf 0.50` (profiled)** | **`58.7 tok/s`** | `55.0 tok/s` (`124.4` PP) | **`44.6 tok/s`** (`145.8` PP) | `35.3 tok/s` (`814.0` PP) | `1,172.1 tok/s` PP (`23.9` TG) | `9,513` slots (`9.30 GiB`) pushed `p1` hit rate to **`86.3%`** (`CPU 24.93 ms`, `waitCPU 18.85 ms`, `111 ms` KFD pause on `16K`) |
| **Clean Final (`launch-gyro-s-128k`: reserve `850`, `--spec 6 --draft-conf 0.55`, no profile)** | **`69.0 tok/s`** (`55.7` pass 1) | **`56.3 tok/s`** (`128.8` PP) | `36.0 tok/s` (`156.6` PP) | `33.6 tok/s` (`789.0` PP) | **`1,187.3 tok/s`** PP (`27.4` TG) | `p1_fib` ckpt: `230` tok in `3333 ms` (**`91.4%`** hit, `168/177` drafts, `0 ms` pause); post-16k `p1`: **`87.8%`** hit; `p4_16k`: `15,618` tok in `13,155 ms` (`0 ms` KFD pause) |

Compared to the final tuned `Gyro-M` run (`43.4 tok/s` warm `p1_fib`, `14.6` `p2_tool`, `23.2` `p3_2k6`, `968.0 tok/s` `p4_16k` PP), `Gyro-S` delivers **`+59%` peak warm TG** (`43.4 -> 69.0 tok/s`), **`+80%` cold `p1_fib` TG** (`31.2 -> 56.3 tok/s`), **`+45%` to `+70%` mixed prompt TG** (`p3_2k6` `23.2 -> 33.6–39.5 tok/s`, `p2_tool` `14.6 -> 36.0–44.6 tok/s`), and **`+23%` end-to-end 16K prefill** (`968.0 -> 1,187.3 tok/s`).

---

## 9. Verification Status

- **`tq_pascal_bench` (`STRATA_TQ_SUB8=0` & `STRATA_TQ_SUB8=1`, `gfx1030`):** passed (`0 failures`, identical `SUM` checksums across `TQ2_T`, `TQK6`, `TQK7`, and `TQP5-7`; `--bench` on `16` groups of `TQK6`/`TQK7` improved `130.5 -> 104.4 us` at `m=1` and `321.1 -> 215.1 us` at `m=8`).
- **`native_grouped_parity` (`STRATA_TQ_SUB8=1 ./build-fn/native_grouped_parity`, `gfx1030`):** passed (`0 failures`, bitwise equal across IQ/Q2/Q3/Q4/Q5/Q6/Q8 grouped shapes).
- **`native_dense_types_parity` (`STRATA_RDNA_Q80_DPP=1 ./build-fn/native_dense_types_parity`, `gfx1030`):** passed (`0 failures`, `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_*`/`Q2_0`/`Q3_K`/`Q5_0` `4-col == 1-col bitwise: yes`).
- **`native_i8_parity` (`build-fn/native_i8_parity`, `gfx1030`):**
  - Default mode (`STRATA_EXPERT_I8_TQ` unset): passed (`all ok`).
  - `STRATA_EXPERT_I8_TQ=1`: passed (`all ok`), covering `TQ2_T/TQ2_T` (`rel RMS 2.142e-03–2.593e-03`) and **`TQK6/TQK7`** `512x256` (`2.622e-03`), `2560x640` (`2.570e-03`), `512x256 had128` (`2.207e-03`), and `2560x640 had128` (`2.288e-03`).
- **`iq_multi_parity`, `fused_tq_default_test`, `fused_tq_hip_test`, `tqp_cpu_test`:** passed (`0 failures` / `all checks passed` / `ok`; AVX-512 subcase in `tqp_cpu_test` skipped on Ryzen 3700X).
- **Trellis CPU/oracle tests (`tq_cpu_parity`, `native_expert_parity`):** skipped (`77`, `build-fn` uses upstream `ggml` without `STRATA_ORACLE_GGML_DIR` trellis traits).
- **Offline Python/Docs validation (`python3 -m unittest tools/test_settings_register.py`, `python3 tools/check --only docs`):** passed (`17/17` OK; `docs` `7/7` passed, `0` failed, `0` skipped).
- **Not run:** `terminal/tools/test_qwen4_intake.py` (system Python lacks `regex`).

---

## 10. What's Next

1. **End-to-end oracle validation on `gfx1030`:**
   - Configure a build with `STRATA_ORACLE_GGML_DIR` (agention llama.cpp fork) to run `tq_cpu_parity` and `native_expert_parity --load-check` on `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf`.
2. **A/B MTP vs DFlash2 (`~1.0–1.1 GiB` VRAM):**
   - With `Gyro-S` already reaching `86–91%` VRAM hit rate at `9,513` slots, `~1,000` extra expert slots from an MTP pack (if prepared for `flash_next`) would put `>42%` of all experts in VRAM, trading against DFlash2's `62–95%` window acceptance rate.
3. **Remaining micro-optimizations (`gfx1030`):**
   - Test `STRATA_I8_GG=1` with `tm=4` (`32.7 KB` LDS -> 2 WGs/CU) for prefill and `STRATA_IQ_W32_DPP` / `hip_lds_barrier()` removal on `gfx1030` decode; evaluate coalesced 32-bit loads without dynamic-lane `__shfl_sync` for `TQK6`/`TQK7`.
