# Mistral Compact on RX 6800

See the [machine and benchmark notes](docs/NOTES_RX6800_MISTRAL.md).
Keep 128K context and a 4096-token prefill chunk while tuning decode.

## Success criteria

- [ ] Sustain at least 40 decode tokens/s on each of ten consecutive
  256-token replies with alternating topics and no restart.
- [ ] Retain about 480 prefill tokens/s on a 16K prompt with zero cached
  tokens and one output token. Both numbers are targets.

## Next run

- [ ] Compare 6, 7 and 8 GiB of reserved RAM with 8 and 10 CPU workers.
  Keep the admission threshold at 3 and the pinned expert limit at 8.
  The earlier 32K slowdown coincided with swap traffic. Check whether it
  recurs at 128K before attributing it to memory pressure.

Run from the repository root on the benchmark machine. Each trial restarts
the server and exposes port 8080 on the LAN without authentication. Use a
trusted network and keep other clients idle.

```sh
NCX_PP_CHUNK=4096 ./sweep_mistral.sh \
  8:3:8:6 8:3:8:7 8:3:8:8 \
  10:3:8:8 10:3:8:7 10:3:8:6
```

- [ ] Repeat in reverse order. Compare wall time, slowest reply, engine
  reads and system-wide swap pages. Check actual pinned RAM in the logs.
  The short suite runs three requests. Extend it to ten for validation.

## Follow-up work in priority order

- [ ] If swap stalls persist, compare HDD swap with NVMe swap and zram
  separately under the same workload.
- [ ] Sweep expert admission thresholds with workers and RAM reserve fixed.
- [ ] Tune cache promotion separately. Track expert evictions and disk reads
  alongside decode speed.
- [ ] Profile HIP kernels once timings are stable. Optimize the largest
  measured cost and check output quality against the baseline.
- [ ] Check draft model support and memory headroom. If both allow it,
  compare speculative decoding with drafting off on the same prompts.
