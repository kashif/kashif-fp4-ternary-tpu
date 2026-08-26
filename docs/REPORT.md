# NVFP4 Ternary Mini-TPU — Engineering Report

**Date:** 2026-08-26 (serialized single-PE revision; original 2026-07-14)
**Target:** Tiny Tapeout TTSKY26c, 1x2 tile, SkyWater SKY130A
**Top module:** `tt_um_kashif_fp4_ternary_tpu`
**Clock:** 5 MHz (SPI SCLK <= clk/6)
**Result:** 7 cocotb tests passing (RTL + GL); measured 40.7% GPL / 35.3%
effective on 1x2 (down from ~64% effective for the original 4x4 parallel
array — ~45.5% total chip area reduction). A 1x1 attempt (~70.6% effective
predicted) correctly failed detailed placement, confirmed by CI.

---

## 1. Objective

An open-silicon accelerator for the E2M1 4-bit floating-point element type
(shared by NVFP4 and MXFP4) with ternary activations that eliminate the
hardware multiplier entirely — plus a second decode mode that runs
Bonsai/BitNet-style ternary/binary weights against INT4 activations on the
same PE.

A later revision (this document) re-architects *how* that datapath is
executed — from a spatial 16-PE systolic array down to one time-multiplexed
PE — to shrink effective utilization well under the fleet's 65%
safe-placement threshold. The numerics are untouched: same E2M1 element
set, same ternary mux-add, same dual decode modes, same exact 7-bit
accumulation, same golden model, same 7/7 tests passing bit-for-bit.

## 2. Design Metrics

| Metric | Value |
|--------|-------|
| PE count | 1, time-multiplexed across all 16 (row,col) outputs |
| Contraction | K = 4 per output (= NVFP4 16-element block / 4) |
| Mode 0 | E2M1 weights (x2 integer domain) x ternary activations |
| Mode 1 | ternary/binary weights x INT4 activations (RUN flag) |
| Multiplier | None (mux-add; mode selects E2M1 LUT vs INT4 decode; one instance, reused) |
| Accumulator | 7-bit signed, exact (max 48 mode 0 / 32 mode 1), per-output in result_mem |
| Block scaling | Host-side: NVFP4 (16/E4M3+FP32), MXFP4 (32/E8M0), or FP16 group scales |
| Activation functions | Host-side (correct only after cross-tile accumulation) |
| I/O | SPI, 16-bit instructions, receive-only; results via STORE on uo_out |
| RUN latency | ~81 cycles (16 outputs x (4 accumulate + 1 commit)) |
| Tile / utilization | 1x2 at 40.7% GPL / 35.3% effective (measured in CI) |

## 3. Architecture

### Why one PE instead of sixteen

The original design scaled the silicon-proven reference
([MILOUDIAS/IEEE_ttsky_mini_tpu_spi](https://github.com/MILOUDIAS/IEEE_ttsky_mini_tpu_spi))
up to a 4x4 output-stationary systolic array: operand memories, skewed
10-cycle wavefront, activations flowing right, weights flowing down. 16
PEs meant 16 copies of the decode/mux-add datapath and 16 sets of pipeline
+ accumulator registers — the dominant cost in the design, and the largest
replication factor of any chip in the fleet (int7-sparse and fp4-sparse
both use 9 PEs; this one used 16).

None of that parallelism was earning its keep. A RUN's operands take
~1500 SPI clocks to load; the RUN itself, even fully serialized to one PE,
takes ~81 cycles — under 6% of the load time. Serializing to one PE cut
total chip area ~45.5% (22209 -> 12107 sq-um-equivalent), the biggest
relative win of the three fleet chips serialized this way, consistent
with 16 being the largest replication factor removed.

### The new architecture

One `pe` instance, reused for every output. `control.v`'s sequencer walks
`(cur_row, cur_col)` row-major through the 16 outputs (2-bit indices exactly
span 0..3, so no out-of-range guard is needed, unlike the fleet's 3x3
chips); for each, `step` counts 0..3 across the contraction steps, driving
4 accumulate cycles into the PE's own `c_reg`, then a 1-cycle commit that
latches the finished value into `result_mem[cur_row][cur_col]` and clears
the PE for the next output. `pe.v` itself is byte-for-byte unchanged —
same E2M1/INT4 dual decode, same ternary mux-add, same 7-bit accumulator,
same accumulator bound (max |acc| = 48 mode 0 / 32 mode 1). `a_out`/`b_out`
(the old systolic pass-through ports) are left unconnected; synthesis
drops the now-dead forwarding registers automatically.

**Bonus: `gl_preheat` is gone.** The original `pe.v` deliberately used
no-reset pipeline registers for `a_reg`/`b_reg` (smaller dfxtp cells);
gate-level simulation needed a zero-operand throwaway RUN to flush their
power-up X before real stimulus, because neighboring PEs in the parallel
array read `a_out`/`b_out` every cycle. With one PE and those ports left
unconnected, `a_reg`/`b_reg` are genuinely dead logic — nothing ever
samples their value, X or otherwise — so the preheat requirement
disappeared along with the array. Removed from `test.py`'s `hw_reset()`.

With no skewed wavefront to feed, `memory_a`/`memory_b` collapsed from
four concurrent per-row/column read ports to a single port each, addressed
directly by `(row-or-col, step)`.

See `Architecture.drawio` and `Dataflow.drawio`.

## 4. Key Engineering Decisions (with the data that forced them)

- **1x1 does not close for the original 4x4-parallel design.** Three CI
  attempts at 3x3-on-1x1 landed at 82.7% / 80.6% / 79.0% effective
  utilization and all failed detailed placement. The reference fits 1x1
  only via 4-bit *truncating* accumulators (results mod 16) plus a die-area
  fix. We kept exactness and took 1x2, then spent the headroom on a 4x4
  array (63.9% utilization, fully green) — see the original decision below.
- **Serializing 16 PEs -> 1 reopened the 1x1 question (this revision).**
  Predicted ~70.6% effective on 1x1 (doubling the measured 35.3% on 1x2) —
  in the gray zone between the fleet's known-good (<=65%) and known-bad
  (79%+) data points, so we tried it empirically rather than assuming.
  Result: `[DPL-0036] Detailed placement failed`, confirming ~70% is also
  over the line, not just 79%+. Reverted to the confirmed-good 1x2. This
  tightens the fleet's placement-rule data: the safe/unsafe boundary sits
  somewhere between 65% and 70%, not just before 79%.
- **SPI is receive-only.** Unchanged from the original design — the
  reference's MISO accumulator readback duplicated the STORE readout path;
  removed for area. (Contrast the companion int7-sparse-tpu chip, which
  keeps MISO and preserved it through its own serialization via a flat
  `result_mem` bus.)
- **No activation-function instruction.** Unchanged: nonlinearities are
  only correct after cross-tile partial-sum accumulation and bias, which
  happen on the host.
- **Constant pins driven from two shared (* keep *) FFs** (one 0, one 1)
  — avoids conb/VGND LVS merges without per-pin registers. Unchanged.
- **CLOCK_PERIOD relaxed to 100 ns** in config.json (design runs at 5 MHz).
  Unchanged.
- **`gl_preheat` removed (this revision)** — see §3. The original design's
  "throwaway first RUN after power-up" requirement no longer applies;
  `hw_reset()` in test.py no longer performs one.

## 5. Verification

Golden model is an independent dense matmul built from first principles
(decode E2M1/INT4 nibbles and ternary codes, multiply in plain Python) — it
shares no structure with the RTL, and is unchanged by the serialization.

| Test | What it verifies |
|------|-----------------|
| `test_known_matmul` | Hand-checked matmul, mixed E2M1 values |
| `test_ternary_semantics` | +1 adds, -1 subtracts, 0 skips |
| `test_int4_mode` | INT4 decode incl. discriminators (0x8: -0 vs -8), mode latched per RUN |
| `test_not_degenerate` | Equal-sum activations must differ (guards against w*sum collapse) |
| `test_run_clears_accumulators` | Back-to-back RUNs don't double — exercises `result_mem` reuse across RUNs |
| `test_negative_zero` | E2M1 -0 is exact zero |
| `test_random` | 12 randomized full-coverage trials, random mode |

Gate-level: `GATES=yes` runs the same suite (3 random trials) against the
synthesized netlist with VPWR/VGND wiring in `tb.v` — no `gl_preheat()`
call needed anymore (§3/§4). The SPI driver's post-instruction wait was
widened from 14 to 100 cycles to cover RUN's new ~81-cycle worst case (was
10 cycles for the parallel array) — a testbench timing parameter only, no
effect on real SPI/clock timing.

## 6. File Structure

```
src/
  project.v     # TT top level, SPI pin wiring, constant-pin FFs
  tpu.v         # control + memories + ONE PE + result memory + result mux
  spi.v         # 16-bit instruction receiver (receive-only)
  control.v     # LOAD/RUN/STORE decode, (row,col,step) sequencer
  memory_a.v    # 4x4 ternary operand memory (2-bit), single-port read
  memory_b.v    # 4x4 value operand memory (4-bit), single-port read
  result_mem.v  # 16x7-bit result store, addressed by (row,col)
  pe.v          # dual-decode mux-add PE (one instance, reused)
test/
  tb.v, test.py, Makefile
docs/
  info.md, Architecture.drawio, Dataflow.drawio, REPORT.md
```

## 7. Companion Designs

- [kashif-int7-sparse-tpu](https://github.com/kashif/kashif-int7-sparse-tpu):
  same reference-derived skeleton, different numerics — Int7+1 weights with
  1:2 structured sparsity along the contraction axis plus a native int8
  dense mode. Also serialized 9 PEs -> 1 in the same optimization pass
  (see its own REPORT.md), landing on a 1x2 tile at 60.3% effective.
  Unlike this chip it keeps its MISO readback path through the
  serialization.
- [kashif-fp4-sparse-tpu](https://github.com/kashif/kashif-fp4-sparse-tpu):
  the sibling chip whose memory-read-mux investigation and serialization
  insight this revision reuses — 1:2-sparse E2M1 weights x INT8
  activations (W4A8), 9 PEs -> 1, 1x2 tile at 60.6% effective.

Together the three chips cover the sparse-integer, low-bit-float x
ternary, and sparse-float x INT8 corners of Roune's "numerics as
competitive lever" argument, and all three now share the same
out-of-the-box lesson: on a SPI-bound TinyTapeout design, spend area on
capability, not on spatial parallelism nothing downstream needs.
