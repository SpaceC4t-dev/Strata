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
