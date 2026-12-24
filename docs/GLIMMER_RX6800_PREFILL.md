# Muse Glimmer prompt processing on Radeon RX 6800

These options were tested on the 16 GB gfx1030 card with the Muse Glimmer
1.5 30B GSQ-RCO IQ3_XXS target and Q4_K DFlash draft. Use one process per
configuration. The engine reads the switches once.

* GLIMMER_RDNA2_FULL_TILES=1 removes bounds checks for aligned matrix
  panels. Incomplete panels retain the checked kernel.
* GLIMMER_RDNA2_SINGLE_EXP=1 computes one exponential per FP16 attention
  update. It can change rounding. Leave it off for the original arithmetic.
* GLIMMER_RDNA2_PREFILL_G=128 uses coarser scales and can change answers.
  The default is 0. Both 64 and 128 now use matching matrix kernels on
  chunks below 256 tokens as well.

For the measured fast configuration, set ENGINE, TARGET and DRAFT to the
three file paths and run this in Bash.

```bash
GLIMMER_RDNA2_FULL_TILES=1 GLIMMER_RDNA2_SINGLE_EXP=1 \
GLIMMER_RDNA2_PREFILL_G=128 GLIMMER_RDNA2_GEMM_PROF=0 \
"$ENGINE" --model "$TARGET" --draft "$DRAFT" --ctx 65536 \
  --prefill-chunk 2048 --ids "$(seq -s, 1000 3047)" --temp 0 --max-tokens 32
```

With automatic FP16 KV, the two runs took 4.5206 and 4.5235 seconds
(453 prompt tokens/s). Using IDs 1000 through 5095 took 9.8419 seconds
(416 prompt tokens/s, one run). These synthetic tests measure throughput.
They do not measure perplexity or long-context quality.

## Optional fused weight unpacking

Set `GLIMMER_RDNA2_FUSE_RP128=1` with `GLIMMER_RDNA2_PREFILL_G=128` to
combine unpacking and regrouping for repacked types 50 through 53.
This avoids writing and reading an intermediate weight panel. Other
types keep the separate repack. The fusion switch defaults to off.

On the same RX 6800, repeating the command above in baseline, fused,
fused, baseline order took 4.5160, 4.4663, 4.4708 and 4.5307 seconds
for prompt processing. This gives 453 and 458 tokens/s respectively.
The 32 output IDs matched across the four runs. For a 512-token check
with profiling enabled, weight preparation took 141.2 ms fused and
194.1 ms baseline. That comparison has one sample per build.

Build the standalone test from the repository root on the same HIP host.
It compares the packed weights and each scale consumed by the grouped
matrix kernel against the two-pass implementation.

```bash
hipcc -std=c++20 -O3 -Wno-unused-value --offload-arch=gfx1030 \
  engine/src/glimmer/tests/glimmer_rp128_test.cu -o /tmp/glimmer-rp128-test -lamdhip64
/tmp/glimmer-rp128-test
```

## Optional G128 shared-memory layout

Add `GLIMMER_RDNA2_SWIZZLE=1` to the previous fast settings, including
fusion. This uses 128 by 64 output tiles with 256 threads. An XOR on the
shared-memory row spreads stores across banks. Vector loads reverse the
permutation. At the edges the kernel duplicates the last valid input row
and guards output writes. Chunks below 128 tokens retain the old kernel.
The switch defaults to off and affects only G128.

RX 6800, FP16 KV, 65,536 context, 2,048-token chunks, profiling off.
Use the command above with IDs from 1000 through 999 plus the prompt length.

| Prompt tokens | Previous fast seconds | New seconds | New tokens/s |
| ---: | ---: | ---: | ---: |
| 1,733 | 3.9194 | 3.6215 | 479 |
| 2,048 | 4.47365 | 4.2379 | 483 |
| 4,096 | 9.7610 | 9.3167 | 440 |

At 2,048 tokens the aligned-only prototype took 4.2376 and 4.2474 s,
between two baseline runs at 4.4661 and 4.4812 s. The table uses the
baseline mean and one final run with partial tiles supported. Other lengths
have one sample per build. All 32 greedy IDs matched the previous fast
build for each length. This comparison does not test G128 quality.

Run the standalone test on gfx1030 to compare full and partial tiles against
the guarded G128 kernel, including output padding.

```bash
hipcc -std=c++20 -O3 -Wno-unused-value --offload-arch=gfx1030 \
  engine/src/glimmer/tests/glimmer_swizzle_test.cu -o /tmp/glimmer-swizzle-test -lamdhip64
/tmp/glimmer-swizzle-test
```
