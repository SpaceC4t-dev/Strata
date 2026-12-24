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

## 9. Gyro-S v3 Prefill Optimization (`2026-12-24`)

Measured on the same RX 6800 16 GB (`gfx1030`) + Ryzen 7 3700X + `31.2 GiB` RAM host using `build-fn/strata` (`d24fa5830`) and **Gyro-S v3** (`Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf`, `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF` commit `ca1b9e0c9a15`, `58,487,015,808` bytes, SHA-256 `68e4837df37cfa9daf095c812da34c85b1688c607c0fac78db2d77c5c0d296fc`). Rebuilt pack at `/mnt/nvme/gguf/packs/gyro-gyro-s-v3` with `iq_pack.py --compat-bf16` (`1.43 GiB` arena; `dense.bin` was byte-identical to the previous `gyro-gyro-s` pack). All runs used the clean config `~/.local/state/strata/launch/gyro-s-v3-128k.json` (DFlash2 `--spec 6 --draft-conf 0.55`, no control vector) on `http://127.0.0.1:8080/v1/chat/completions` (`temperature=0`).

### Key Finding: `--kv k8v4` Bypassed `qsa_pattn_batch` on `gfx1030`

Profiling the `18,024`-token prompt with `STRATA_PREFILL_TIMING=1` (`15,872 ms` GPU timeline, `1,085.3 tok/s` end-to-end) showed `qsa attn` taking **`2,922 ms` (18.4%)**. In [qsa_pattn.cu](../engine/src/kernels/cuda/qsa_pattn.cu), `qsa_pattn_batch` (`STRATA_PATTN_SM60=1`, the fast wave32 HIP prompt-attention path) rejects `pools.v_q4 != nullptr`, while `qsa_prompt_attn_batch` is CUDA-only (`STRATA_PA_SM80=0`). With `--kv k8v4`, every QSA layer allocated `+889 MiB` of `pattn` scratch and then fell back to `qsa_decode_attn_batch`.

Switching to **`--kv int8`** enabled `qsa_pattn_batch` and cut `qsa attn` by **-53%** on 18K (`2,927 -> 1,379 ms`) and **-61%** on 3K (`391 -> 154 ms`), while also cutting `qsa proj` by **-15%** (`853 -> 727 ms`). Raising `--prefill` to **`20480`** processed the entire 18K prompt in one chunk (`wait copy`: `896 -> 121 ms`, `gemm gate/up`: `5,242 -> 3,813 ms`), and **`STRATA_GDN_PP=2`** (`gdn_rec_quad2c_kernel`, bit-identical) cut `gdn recurrence` by **-21.6%** on 18K (`1,072 -> 840 ms`) and **-21.8%** on 3K (`165 -> 129 ms`).

### Measured A/B Sweep (`gfx1030`, `Gyro-S v3`, `bench_gyro_v3.py`)

| Arm | Change | Slots | `p3_2k6` (`3,052` tok) PP / `qsa attn` | `p4_16k` (`18,029` tok) GPU ms / PP / TG | `p4_16k` `gemm` / `qsa attn` / `gdn rec` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`base`** | `--prefill 8192 --kv k8v4 --vram-reserve-mib 850`, `GDN_PP=1` | `9,513` | `812.7 t/s` / `355 ms` | `15,872 ms` / `1,058.8 t/s` / `40.1` | `5,242` / `2,922` / `1,093` | `969 MiB` free, `0` KFD pauses |
| `pcie090` | `base` + `--pcie-frac 0.90` | `9,513` | `846.9 t/s` / — | — / `1,065.9 t/s` / `38.0` | — | More cold faults; rejected |
| **`res600`** | `base` + `--vram-reserve-mib 600` | `9,763` | `839.6 t/s` / — | — / `1,096.8 t/s` / `45.4` | — | `719 MiB` free, `p1_warm` `46.8 -> 48.8 t/s` |
| `pf12k` | `base` + `--prefill 12288` | `9,513` | `844.3 t/s` / — | — / `1,174.1 t/s` / `41.3` | — | 18K in 2 chunks |
| `qsa_b64` | `base` + `STRATA_QSA_ATTN_BATCH64=1` + `STRATA_GDN_REC_WARP=1` | `9,513` | `865.5 t/s` / — | — / `1,059.1 t/s` / `39.3` | — | `GDN_REC_WARP` is Volta-only; `BATCH64` regressed `pf20k_pad` (`1,247.7 t/s`) |
| `pf12k_k8v4` | `--prefill 12288 --kv k8v4 --vram-reserve-mib 600` | `9,763` | `575.3 t/s` / `391 ms` | `14,566 ms` / `1,174.7 t/s` / `47.6` | `4,501` / `2,927` / `1,106` | `pattn` skipped on `v_q4` |
| `pf12k_int8_nopattn` | `--prefill 12288 --kv int8 --vram-reserve-mib 600`, `PATTN_SM60=0` | `9,707` | `466.4 t/s` / `337 ms` | `14,430 ms` / `1,175.0 t/s` / `45.8` | `4,610` / `2,846` / `1,108` | Control without `qsa_pattn` |
| **`pf12k_int8`** | `--prefill 12288 --kv int8 --vram-reserve-mib 600`, `PATTN_SM60=1` | `9,707` | `794.4 t/s` / **`154 ms`** | `12,840 ms` / **`1,313.3 t/s`** / `48.8` | `4,433` / **`1,379`** / `1,108` | `0` KFD pauses |
| `pf16k_int8` | `--prefill 16384 --kv int8 --vram-reserve-mib 600` | `9,855` | `831.7 t/s` / `168 ms` | `12,940 ms` / `1,313.8 t/s` / `46.4` | `4,522` / `1,380` / `1,111` | Still 2 chunks at 18K |
| `pf12k_int8_i8n8` | `pf12k_int8` + `STRATA_I8_N8=1` | `9,707` | `445.4 t/s` / `256 ms` | `13,071 ms` / `1,299.5 t/s` / `43.7` | `4,643` / `1,382` / `1,109` | Slightly slower; rejected |
| **`pf20k_int8`** | `--prefill 20480 --kv int8 --vram-reserve-mib 600` | `9,905` | `848.8 t/s` / `154 ms` | `11,699 ms` / **`1,375.4 t/s`** / `45.7` | **`3,830`** / `1,381` / `1,072` | 18K in 1 chunk; `wait copy` `160 ms` |
| `pf20k_pad` | `pf20k_int8` + `STRATA_PF_PAD=1` | `9,905` | `833.0 t/s` / `166 ms` | `11,718 ms` / `1,372.9 t/s` / `45.4` | `3,825` / `1,423` / `1,073` | Flat; rejected |
| `pf20k_pad_gemm` | `pf20k_pad` + `STRATA_PF_GEMM=1` | `9,905` | `801.0 t/s` / `153 ms` | `11,754 ms` / `1,363.2 t/s` / `48.6` | `3,870` / `1,385` / `1,074` | Slightly slower; rejected |
| `pf20k_pad_res500` | `pf20k_pad` + `--vram-reserve-mib 500` | `10,005` | `445.0 t/s` / `151 ms` | `13,692 ms` / `1,173.6 t/s` / `49.2` | `4,768` / `1,381` / `1,092` | `dequant` spiked to `939 ms`; rejected |
| `pf32k_pad` | `--prefill 32768 --kv int8 --vram-reserve-mib 600` + `STRATA_PF_PAD=1` | `9,905` | `680.1 t/s` / `152 ms` | `12,998 ms` / `1,304.2 t/s` / `43.3` | `4,492` / `1,383` / `1,109` | Clamped below 18K single chunk; rejected |
| `fuse_cw` | `pf12k_int8` + `STRATA_PF_FUSE_COMBINE_WRITE=1` | `9,707` | `400.0 t/s` / `151 ms` | `13,010 ms` / `1,300.5 t/s` / `45.5` | `4,547` / `1,422` / `1,111` | Slower; rejected |
| `gdn_head0` | `pf12k_int8` + `STRATA_GDN_HEAD=0` | `9,707` | — | `13,412 ms` / `1,272.8 t/s` / — | `4,569` / `1,382` / `1,584` | `gdn rec` `+43%` slower; rejected |
| `gdn_pipe0` | `pf12k_int8` + `STRATA_GDN_HEAD=0` + `STRATA_GDN_PIPELINE=0` | `9,707` | `780.9 t/s` / `226 ms` | `13,355 ms` / `1,272.8 t/s` / `44.9` | `4,518` / `1,382` / `1,679` | `gdn rec` `+52%` slower; rejected |
| `i8_tm4` | `pf12k_int8` + `STRATA_I8_TM=4` | `9,707` | `483.9 t/s` / `172 ms` | `14,386 ms` / `1,186.6 t/s` / `45.1` | `5,931` / `1,378` / `1,110` | `gemm` `+34%` slower; rejected |
| **`pf20k_pp2_r600`** | **`pf20k_int8` + `STRATA_GDN_PP=2`** | **`9,905`** | `784.0 t/s` / `154 ms` | **`11,501 ms` / `1,377.3 t/s` / `39.6`** | **`3,813`** / `1,381` / **`840`** | `KRYPTON-4729`, `0` KFD pauses (`r850`: `1,277.9 t/s`, `885 ms` `gdn rec`) |

### Exploratory Kernel Patches Tested and Reverted

- **`tq_states4` coalesced `u32`+`u16` loads for `TQK6`/`TQK7` (`iq_kernels.cu`):** bit-identical in `tq_pascal_bench` (`0 failures`, matching `SUM` checksums), but `BENCH grouped TQK6/TQK7` went `105.5 -> 107.1 us` (`m=1`) and `217.9 -> 220.6 us` (`m=8`), and `BENCH mmvq TQK7` went `30.8 -> 31.2 us` (`nc4`: `41.4 -> 43.2 us`). Reverted.
- **`STRATA_PATTN_MAX_BATCH` / `STRATA_PATTN_CPB` (`qsa_pattn.cu`):** capping `blocks` batch size (`512`, `384`, `256`, `128`) or setting `cpb=8` regressed 18K `qsa attn` (`1,366 ms` default vs `1,431` / `1,428` / `1,510` / `1,611` / `1,481 ms`) because extra launch/tail overhead outweighed Infinity Cache reuse. Reverted.

### Clean Final Verification (`gyro-s-v3-128k.json`, no timing env)

Kept `--prefill 20480 --kv int8 --vram-reserve-mib 600` and `STRATA_GDN_PP=2` (`9,905` expert slots, `9.68 GiB` VRAM, `+392` slots over baseline):

| Case | Tokens (PP / TG) | PP speed | TG speed | Draft accept | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `p1_fib` (cold) | `92 / 256` | `78.9 t/s` | `31.8 t/s` | `138/207` | Cold page cache |
| `p2_tool` | `323 / 31` | `119.7 t/s` | `5.4 t/s` | `21/29` | Cold stall, output `391` |
| `p3_2k6` | `3,052 / 125` | **`873.9 t/s`** | `38.5 t/s` | `83/115` | `75.3%` hit, `0 ms` KFD pause |
| **`p4_16k`** | `18,029 / 78` | **`1,392.3 t/s`** (`+31.5%` vs `1,058.8`) | **`45.3 t/s`** | `51/72` | Exact **`KRYPTON-4729`**, `150 ms` KFD pause |
| `p1_warm` | `92 / 256` | `85.7 t/s` | `41.4 t/s` | `140/207` | `88.4%` hit, `1,164 ms` KFD pause (`~51 t/s` net) |
| **`n32k`** | `35,969 / 46` | **`1,436.4 t/s`** (`25.04 s`) | **`42.6 t/s`** | `28/45` | Exact **`NEBULA-9184`**, `329 ms` KFD pause |

**Observed limit:** with `--kv int8` on 16 GB VRAM, `strata serve` auto-clamped `--kv-resident` from `20480` down to **`4096`**, producing KV-streaming overflow warnings (`93.4%` VRAM hit at 18K, `89.8%` at 36K) and `150–1,164 ms` KFD memory-move pauses during the clean verification run. Both needle checks passed.

---

## 10. Gyro-S v3 Follow-Up: `k8v4` `qsa_pattn`, `--kv-resident`, and `GDN_PP=3` (`2026-12-24`)

Built and measured on the same RX 6800 16 GB (`gfx1030`) + Ryzen 7 3700X + `31.2 GiB` RAM host (`build-fn/strata`, `gyro-s-v3-128k.json`).

### Changes Kept

1. **`--kv-resident 20480` pinned in `user_args` (`vram_fit.py`):** Previously `--kv-resident 20480` was only in `args`, so `strata serve`'s `vram_fit.py` rewrote it down to `4096` (`KV_RESIDENT_MIN`), causing KV-streaming `OVERFLOW` warnings on 18K (`93.55%` VRAM hit, `102.4 MiB` from RAM) and 36K (`89.81%`). Pinning `"--kv-resident", "20480"` in `user_args` eliminated all overflow warnings on `p4_16k` with the same prefill (`10,604 ms` vs `10,605 ms` on `14,743` tok) and higher decode hit rate (`87.1%` vs `82.9%`).
2. **`k8v4` (`pools.v_q4 != nullptr`) support in [qsa_pattn.cu](../engine/src/kernels/cuda/qsa_pattn.cu):** Added `ps_value_d4_kernel<VQ4>` (using two `__ldg` `uint16_t` reads per 4-nibble `block_q4_0` group, no alignment warnings) so hybrid `--kv k8v4` runs the fast `qsa_pattn` path instead of falling back to `qsa_decode_attn_batch`. Under `STRATA_PREFILL_TIMING=1` (`14,738` tok, `0 ms` KFD pause), `qsa attn` with `k8v4` dropped from **`2,927 ms` -> `1,203–1,219 ms` (`-58%` to `-59%`)**, giving `+56` expert cache slots (`9,763` vs `9,707` for `int8`) and `-358 MiB` pinned RAM (`1.20 GiB` vs `1.55 GiB`).
3. **`STRATA_GDN_PP=3` (`gdn_rec_quad2c_t_kernel<true>` in [kernels.cu](../engine/src/prefill/kernels.cu)):** Replaced the 16 `ds_bpermute_b32` LDS shuffles per token in `gdn_rec_quad2c_kernel` with register-to-register wave32 DPP `row_xmask:8` (`0x168`) + `v_permlanex16`. Cut `gdn recurrence` on `14,738` tokens from **`661 ms` -> `624 ms` (`-5.6%`)**.
4. **Wave32 DPP in `i8_had128_quantize_kernel` + GFX10 LDS-only `iq_sync_lds()` ([i8_expert.cuh](../engine/src/kernels/cuda/i8_expert.cuh), [iq_kernels.cu](../engine/src/kernels/cuda/iq_kernels.cu)):** Replaced `__shfl_xor_sync` inside `i8_had128_quantize_kernel` with DPP/`permlanex16`, and enabled `s_waitcnt lgkmcnt(0)` + `s_barrier` (with workgroup local release/acquire fences) in `iq_sync_lds()` for `gfx1030–1032`.
5. **Opt-in switches added (default off):** `STRATA_I8_GG=1` (`I8BSmem<T, GG>` / `i8b_kernel<T, GU, GG>`) and `STRATA_DENSE_I8_SLICE_MIB` (default `16`).

### Measured Results (`gyro-s-v3-128k`, `p4_16k` = `14,743` tok, `n32k` = `29,461` tok)

| Arm | Slots / Pinned KV | `p3_2k6` PP / TG | `p4_16k` PP / TG | `p1_warm` PP / TG | `n32k` PP / TG & notes |
| --- | --- | --- | --- | --- | --- |
| `kv_4096_warm` (`int8`) | `9,905` / `1.55 GiB` | `842.8 / 46.2` | `1,390.2 / 41.8` (`OVERFLOW`) | `121.7 / 43.6` | — |
| `kv_20480` (`int8`) | `9,707` / `1.55 GiB` | `148.3 / 42.0` (`12.9 s` KFD) | `1,390.4 / 43.8` (`87.1%` hit) | `120.3 / 41.2` | — |
| `clean_pp2_k8v4` (`GDN_PP=2`) | `9,763` / `1.20 GiB` | `215.5 / 42.6` (`5.2 s` KFD) | `1,358.2 / 45.3` (`0 ms` KFD) | `124.0 / 41.5` | `KRYPTON-4729` OK |
| `clean_pp3_s32_k8v4` (`SLICE=32`) | `9,763` / `1.20 GiB` | `220.1 / 34.1` (`6.6 s` KFD) | `1,362.2 / 42.1` (`112 ms` KFD) | `109.2 / 41.4` | — |
| **`clean_pp3_k8v4_32k` (kept)** | **`9,763` / `1.20 GiB`** | **`536.6 / 42.6`** (`0 ms` KFD) | **`1,365.0 / 43.1`** (`0 ms` KFD) | **`136.7 / 43.5`** (`0 ms` KFD) | **`1,407.1 / 55.0`** (`88.4%` hit, `0 ms` KFD, `NEBULA-9184` OK) |

*Timing note (`STRATA_PREFILL_TIMING=1` on `p4_16k`, `14,738` tok, `gdn_pp2_k8v4`):* **`9,674 ms` pure GPU timeline (`1,523 tok/s`)** — `dense_i8` total `~3,432 ms` (35.5%), MoE `i8b` `3,230 ms` (33.4%), `qsa attn` (`k8v4`) `1,219 ms` (12.6%), `gdn recurrence` `695 ms` (7.2%; `624 ms` with `GDN_PP=3` vs `661 ms` baseline), `dequant` stall `56 ms` (0.6%). Host chunk setup/wait/PLE inside `PfTimer` totaled `~1 ms`.

### Tested and Rejected

- **`STRATA_PATTN_FUSED=1` (online-softmax fused score+value, removed):** `11,751 ms` (`k8v4`) / `11,846 ms` (`int8`) vs `10,851` / `11,236 ms` two-pass (`+800–900 ms` slower; 4× V re-reads and high register pressure from `qa/qb[12]`).
- **Pure-FP32 WY chunked GDN scan (`GCH=32`, `GDV=8`, `54 KB` LDS, removed):** `gdn recurrence` regressed from `695 ms` -> `1,049 ms` (`+51%`) on 15K and `118 ms` -> `189 ms` (`+60%`) on 3K.
- **`STRATA_I8_GG=1` (global L1 codebook in `i8b_kernel`, left opt-in off):** `gemm gate/up` went `3,190 ms` -> `4,176 ms` in `t_k8v4` vs `t_i8_gg1` (LDS `s_grid` wins on `gfx1030`, though `t_i8_gg1` also had a `6.2 s` KFD pause).
- **`STRATA_DENSE_I8_ROT_BLOCK=256`:** `1,330.9 tok/s` (`-4.3%`, disables `quant_rows_v3`).
- **`STRATA_DENSE_I8_MIN_N=512`:** `1,324.1 tok/s` (`-4.8%`, drops `hc down` back to FP16).
- **`STRATA_DENSE_I8_SLICE_MIB=64`:** shaved `~22 ms` off `gdn`/`qsa` projections but raised `hc down` (`373 -> 426 ms`).

### Realistic Ceiling & NVMe Fallback Degradation (`24.02 GiB` experts, `9,763` VRAM slots)

With DFlash2 + `k8v4` + `--kv-resident 20480` + `--vram-reserve-mib 600`, **`9,763` experts (`39.7%`, `9.54 GiB`)** live in VRAM and **`14,813` (`60.3%`, `14.48 GiB`)** remain outside VRAM — fitting inside the `~24–26 GiB` free OS page cache on this `31.2 GiB` RAM host. Once warm, steady-state runs are **RAM/PCIe-bound**, not NVMe-bound.

- **Warm-RAM realistic ceiling (this box):**
  - **Prefill (15K–30K):** `~1,600–1,800 t/s` (currently `1,365–1,407 t/s`; `9,674 ms` = `1,523 t/s` pure GPU at 14.7K, capped by `dense_i8` `35.5%` + MoE `i8b` `33.4%` + `qsa attn` `12.6%` + `gdn rec` `6.5%`).
  - **Prefill (3K):** `~850–1,000 t/s` (currently `536.6 t/s`, capped by `15.55 GB` PCIe stream floor `0.55 s` + launch/dequant overhead).
  - **Decode (mixed / 15K–30K):** `~55–65 t/s` (currently `42.6–55.0 t/s`; `50–76%` of decode time is `decode waited` on `16–17%` misses).
  - **Decode (warm/repetitive):** `~70–80 t/s` (earlier `p1_fib` ckpt peaked at `69.0 t/s`).
- **Calculated NVMe fallback ceilings (`2.50 GB/s` seq / `1.50 GB/s` random, `480 × 1.05 MB` = `503.8 MB/tok` un-deduped):**
  - `88%` hit (`60.5 MB/tok` missed): `41.4 t/s` seq / `24.8 t/s` random (`82.7 t/s` seq with ~2× DFlash2 batch dedup).
  - `84%` hit (`80.6 MB/tok` missed): `31.0 t/s` seq / `18.6 t/s` random (`62.0 t/s` seq with ~2× dedup).
  - `79%` hit (`105.8 MB/tok` missed): `23.6 t/s` seq / `14.2 t/s` random (`47.3 t/s` seq with ~2× dedup).
  - 1-chunk prefill (`15.55 GB` streamed): `6.22 s` floor at `2.50 GB/s` (`~458 t/s` max at 3K, `~2,371 t/s` max at 14.7K); `10.37 s` floor at `1.50 GB/s` (`~275 t/s` at 3K, `~1,422 t/s` at 14.7K).
- **Observed cold NVMe & KFD degradation (measured in logs):**
  - **`p3_2k6` prefill:** `536.6 t/s` warm (`4,645 ms` GPU) -> `~215 t/s` cold (`13,216 ms` GPU, `dequant` stall `9,227 ms`) = **`-60%` (`2.5–2.8×` slower)**.
  - **`p4_16k` prefill:** `1,365–1,523 t/s` warm (`9,674 ms` GPU) -> `970–1,071 t/s` (`13,758 ms` GPU) = **`-25%` to `-35%`** (up to `-50%` fully cold).
  - **`p1_fib` decode:** `43.5 t/s` warm (`60.3 MB` OS read) -> `31.8 t/s` cold (`6,439 MB` OS read, `428` major faults) = **`-27%`**.
  - **Worst tail (KFD page-move pause):** `p2_tool` dropped to **`5.4 t/s`** (`4,887 ms` pause) and `p3_2k6` to **`135–150 t/s`** (`12–14 s` pause) — **`5–8×` tail spike**.

---

## 11. Decode Breakthrough (`--resident-experts` + `STRATA_ADAPT_MID=1`) & `dense_i8.cu` Tuning (`2026-12-24`)

Measured on the same RX 6800 16 GB (`gfx1030`) + Ryzen 7 3700X + `31.2 GiB` RAM host (`build-fn/strata`, `gyro-s-v3-128k.json`).

### Root Cause Found via `STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1`

With `--mmap-experts`, the `14.48 GiB` uncached experts lived in **unpinned** OS page cache, so `FileExpertSource::pcie_layer()` returned `false` (`expert_source.cpp`). Every decode workload printed **`PCIe 0.00`** despite the engine probing `28.2 GB/s` and selecting `pcie_frac 0.80`:

- `p3_2k6` (`64.58 ms/win`): CPU experts `3.90/layer`, `PCIe 0.00`, `CPU 23.33 ms`, `waitCPU 32.22 ms`, `jobs 8.01 ms`, `adapt join 3.44 ms`.
- `p4_16k` (`59.95 ms/win`): CPU experts `3.74/layer`, `PCIe 0.00`, `CPU 23.59 ms`, `waitCPU 18.19 ms`, `adapt join 3.37 ms`.
- `p1_warm` (`70.56 ms/win`): CPU experts `5.90/layer`, `PCIe 0.00`, **`CPU 33.80 ms` / `waitCPU 28.53 ms`**, `VRAM hits 6.78 ms`, `plan+bell 4.07 ms`, `adapt join 3.46 ms`, `jobs 2.33 ms`.

### Changes Kept

1. **`--resident-experts` in `gyro-s-v3-128k.json`:** Pins the `22.47 GiB` cache complement (all `14,813` uncached experts plus all `8,171` lendable prefill slots) in RAM. Enables `pcie_layer()` so misses split across PCIe 4.0 x16 (`28.2 GB/s`) and CPU (`8.1 GB/s`), eliminates file blob reads during decode/prefill restoration, and cuts `adapt join` (`3.46 -> 0.00 ms/win`) and `jobs` (`2.33 -> 0.04 ms/win`). Trade-off: `~45–71 s` one-time server startup and tight RAM headroom (`22.47 GiB` + `1.20 GiB` pinned KV on `31.2 GiB` host).
2. **`STRATA_ADAPT_MID=1` in `gyro-s-v3-128k.json`:** Enables the mid-coverage (`15%–65%`; `39.7%` here) adaptive curve (`every 4 -> 2`, `swaps 96 -> 192`, `decay 0.70 -> 0.92`, default on CUDA, off on HIP). Raised `p1_warm` hit rate from `92.2% -> 95.2%` (`PCIe 4.59 -> 3.20/layer`, `CPU 1.58 -> 1.16/layer`).
3. **`engine/src/prefill/dense_i8.cu`:**
   - Added `quant_rows_v3_64` + `launch_quant_v3_64` (wave32 DPP H64 for `K=320`, 0 LDS, 0 barriers; standalone microbench `14.2 -> 1.5 ms`, `9.2x`).
   - Replaced `__shfl_xor` in `quant_rows_v3`'s `m`-reduction with `qv3_xor<o>` (DPP/`permlanex16`).
   - Added `float4` coalesced stores in `i8_gemm_f16o` `MODE == 1` (`F32O`) and `__ldg` hints on `um.R`, `um.rs`, `um.w` in `MODE == 2` (`hc_up` epilogue).
   - Improved clean `--mmap-experts` baseline (`di8_opt_c`) to `p3_2k6 723.2 / 44.5`, `p4_16k 1,371.8 / 42.9`, `p1_warm 130.6 / 43.4`, `n32k 1,403.5 / 53.8`.

### Measured Results (`gyro-s-v3-128k`, `p4_16k` = `14,743` tok, `n32k` = `29,461` tok)

| Run | `p3_2k6` PP / TG | `p4_16k` PP / TG | `p1_warm` PP / TG | `p1_warm` hit / `ms/win` | `n32k` PP / TG & notes |
| --- | --- | --- | --- | --- | --- |
| `dec_prof_base` (`--mmap-experts`) | `200.8 / 38.4` (`6.3s` KFD) | `1,351.7 / 40.4` (`122ms` KFD) | `123.3 / 40.3` (`0ms` KFD) | `76.9%` / `70.56` | `PCIe 0.00` |
| `di8_opt_c` (prior clean best, `--mmap`) | `723.2 / 44.5` (`0ms` KFD) | `1,371.8 / 42.9` (`0ms` KFD) | `130.6 / 43.4` | — | `1,403.5 / 53.8` (`140ms` KFD) |
| `res_exp` (`--resident-experts`) | `836.6 / 51.6` (`658ms` KFD) | `1,506.8 / 33.8` (`767ms` KFD in TG) | `214.7 / 58.2` (`0ms` KFD) | `92.2%` / `52.97` | `PCIe 4.59`, `0` file reads |
| `res_mid` (`+ STRATA_ADAPT_MID=1`) | `624.0 / 51.0` (`2.1s` KFD) | `1,236.7 / 54.1` (KFD on PP) | `217.8 / 63.3` (`0ms` KFD) | `95.2%` / `48.15` | `PCIe 3.20`, `CPU 8.21 ms` |
| `mid_fetch2` (`ADAPT_OVERLAP=0`, `FETCH=2`) | `169.6 / 50.7` (`16.7s` KFD) | `755.7 / 51.4` (`9.7s` KFD) | `216.4 / 59.9` (`0ms` KFD) | `95.1%` / `50.85` | `FETCH` disabled in resident mode |
| `mid_pf65` (`--pcie-frac 0.65`) | `947.1 / 39.1` (`1.3s` KFD) | `1,502.5 / 26.5` (`1.4s` KFD) | `208.2 / 63.4` (`0ms` KFD) | `92.2%` / `47.48` | Higher `CPU` (`12.36` vs `7.89 ms`) |
| `mid_spec7_r850` (`spec=7`, `conf=0.50`, `res=850`) | `588.8 / 50.9` (`2.1s` KFD) | `1,509.0 / 31.7` (`957ms` KFD) | `218.1 / 62.4` (`0ms` KFD) | `95.2%` / `50.06` | `9,513` slots (`-250`), KFD unchanged |
| **`final_res_mid_32k` (kept)** | **`806.8 / 52.7`** (`626ms` KFD) | **`1,500.1 / 53.7`** (`0ms` KFD) | **`197.0 / 63.2`** (`0ms` KFD) | **`95.2%` / `48.20`** | **`1,471.8 / 58.9`** (`406ms` KFD, `KRYPTON-4729` & `NEBULA-9184` OK) |

*GPU timeline (`STRATA_VERIFY_PROFILE=1`, `mid_fetch2.log`, `p1_warm`, `44.87 ms/win`):* `VRAM hits` `7.26 ms` (`5.48` GDN + `1.78` QSA) + `PCIe grp` `1.89 ms` = **`9.15 ms` (`20.4%`)**, `waitB` (PCIe DMA) `6.42 ms`, `plan+bell` (incl. `hc-read1` + router) `4.12 ms`, `q8+qkv/q-idx` `3.80 ms`, `draft` `3.62 ms`, `hc-read0` `2.84 ms`, `waitCPU` `2.74 ms`, `shared+quant` `2.49 ms`, `z` `2.45 ms`, `out-proj` `2.38 ms`, `head` `1.96 ms`.

### Tested and Reverted / Ruled Out

- **`TQK6` dead-4th-load skip (`iq_kernels.cu`, reverted):** `tq_pascal_bench --bench` stayed flat at `30.4 us (140 GB/s)` (`grouped TQK6/TQK7 m=1 105.5 us`), confirming `TQK6` is compute/LDS-bound on `gfx1030`.
- **`s_lut32` (`8 KB uint32_t` LDS codebook in `iq_kernels.cu`, reverted):** parity passed (`0 failures`, identical checksums), but `grouped TQK6/TQK7` regressed for `m >= 2` (`m=1: 105.5 -> 104.9 us`, `m=2: 109.0 -> 109.8`, `m=3: 118.2 -> 118.6`, `m=4: 127.4 -> 128.0`, `m=8: 217.5 -> 219.9 us`).
- **`STRATA_TQ_ROWCH` sweep (`1..32`, `STRATA_TQ_SUB8=1`):** default `4` is optimal (`1: 112.2`, `2: 108.5`, **`4: 105.5`**, `8: 107.4`, `16: 107.0`, `32: 114.2 us`). `STRATA_TQ_SUB8=0` regressed massively (`m=1: 132.1`, `m=4: 181.0`, `m=8: 324.5 us`).
- **`STRATA_ADAPT_FETCH=2`:** disabled by engine under both `STRATA_ADAPT_OVERLAP=1` and `--resident-experts` (`the resident RAM mode`).
- **`STRATA_ADAPT_OVERLAP=0`:** slower (`p1_warm` `59.9` vs `63.2–63.6 t/s`, `adapt wait` `2.21` vs `0.13 ms/win`).
- **`--pcie-frac` sweep on `--mmap-experts`:** `pf_000` (`42.7` / `43.2`), `pf_050` (`41.8` / `38.1`), `pf_090` (`42.9` / `43.7`), `pf_100` (`50.0` on 64 tok / `40.8`); on `--resident-experts` + `STRATA_ADAPT_MID=1`, `mid_pf65` tied on `p1_warm` (`63.4`) with higher CPU time (`12.36 ms` vs `7.89 ms`); `mid_pf90` timed out at 120 s health wait during complement pinning.
- **CPU AVX2 `8 KiB` L1D LUT vs `256 KiB` `g_table` (Zen 2 standalone bench):** `256 KiB` won (`647.8 us` vs `1,019.5 us`, `0.64x`).
- **`norm_w32_f4` (standalone bench, not applied):** `72.5 -> 70.9 ms` (`449 -> 459 GB/s`, negligible).

---

## 12. Verification Status

- **2026-12-24 (`--resident-experts` + `ADAPT_MID=1` + `dense_i8.cu`):** `final_res_mid_32k` (`p3_2k6`, `p4_16k` `KRYPTON-4729`, `p1_warm`, `n32k` `NEBULA-9184`, all `ok=True`), `tq_pascal_bench --bench` (`0 failures`), `native_grouped_parity` (`0 failures`), `strata` rebuilt cleanly after reverting `iq_kernels.cu`, `gyro-s-v3-128k.json` validated. Not run: dedicated `dense_i8.cu` (`STRATA_DENSE_I8_CHECK` / `QV2=2`) parity check, `STRATA_ORACLE_GGML_DIR` parity, and Flash-Next MTP vs DFlash2 A/B (no Flash-Next MTP pack downloaded yet).

- **2026-12-24 (`Gyro-S v3` follow-up):** `native_grouped_parity` (`STRATA_TQ_SUB8=1`: `0 failures`), `qsa_pattn_parity` (`468 cases, 0 differ -> PASS`), `native_i8_parity` (`STRATA_EXPERT_I8_TQ=1`, both `GG=0` and `GG=1`: `all ok`, identical RMS `2.207e-03–2.622e-03` on `TQK6/TQK7`), `tq_pascal_bench --bench` (`0 failures`), `bench_gyro.py` (`KRYPTON-4729`, `NEBULA-9184` OK). Not run: `STRATA_ORACLE_GGML_DIR` parity (not present locally) and Flash-Next MTP vs DFlash2 A/B (no Flash-Next MTP pack downloaded yet; only Qwen4's `mtp-rt-blk40` is on disk).
- **2026-12-18 (`Gyro-S` / `Gyro-M`):**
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

## 13. What's Next

1. **Remaining Gyro-S v3 prefill targets (`11,501 ms` GPU + `~1,589 ms` untimed gap at 18K):**
   - Profile the `~1,589 ms` gap between `prompt_ms` (`13,090 ms`) and timed GPU prefill (`11,501 ms`).
   - Audit `dense_i8.cu` (`gdn proj` `1,332 ms`, `qsa proj` `729 ms`, `hc` `1,586 ms`, `gdn out` `448 ms`) and `i8b_kernel` (`TQK6`/`TQK7` codebook lookups, `3,813 ms`) on `gfx1030`.
   - Evaluate fused online-softmax `qsa_pattn` (avoiding the intermediate `blocks` DRAM round-trip) and a HIP chunked/parallel GDN recurrence scan (`STRATA_GDN_CHUNKED` / `STRATA_GDN_TC` are currently CUDA-only).
   - Check `--kv-resident 20480` directly against `build-fn/strata` vs `strata serve`'s auto-clamp to `4096` with `--kv int8`.
2. **End-to-end oracle validation on `gfx1030`:**
   - Configure a build with `STRATA_ORACLE_GGML_DIR` (agention llama.cpp fork) to run `tq_cpu_parity` and `native_expert_parity --load-check` on `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf`.
3. **A/B MTP vs DFlash2 (`~1.0–1.1 GiB` VRAM):**
   - Without DFlash2, `--kv k8v4 --vram-reserve-mib 850` held `10,325` experts (`+812` slots vs `9,513` with DFlash2); compare against a Flash-Next MTP pack (`~6 GB` download).
4. **Remaining decode micro-optimizations (`gfx1030`):**
   - Note: `I8Smem<145/146, 4, true>` is `49,152 B` (still 1 WG/CU on `gfx1030`, not `32.7 KB`), and `STRATA_IQ_W32_DPP` is already `1` on `gfx1030`. Remaining decode angles are LDS codebook bank-conflict reduction (`TQK6`/`TQK7` `159 GB/s`) and `hip_lds_barrier()` on `gfx1030`.
