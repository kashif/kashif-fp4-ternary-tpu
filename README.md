![](../../workflows/gds/badge.svg) ![](../../workflows/docs/badge.svg) ![](../../workflows/test/badge.svg) ![](../../workflows/fpga/badge.svg)

# NVFP4 Ternary Mini-TPU

Computes `C = A x W` with **NVFP4 (E2M1) 4-bit floating-point weights** and
**ternary {-1, 0, +1} activations** — and **no hardware multiplier
anywhere**. Runs on a single time-multiplexed PE (not a 16-PE array — SPI
dominates latency either way, so spatial parallelism bought nothing but
area). Fits a Tiny Tapeout 1x2 tile at 35.3% effective utilization, down
from ~64% for the original 4x4 parallel array.

- [Read the documentation for project](docs/info.md)

## Why it's interesting

### No multiplier

With ternary activations, multiply-accumulate reduces to add / subtract /
skip:

| Activation | Operation |
|-----------|-----------|
| +1 | `acc += weight` |
| -1 | `acc -= weight` |
| 0  | `acc` unchanged |

The most expensive cell in a conventional PE simply doesn't exist here — each
PE is an E2M1 decoder, a mux, and a 7-bit adder.

### NVFP4 elements, same as Blackwell (and how MXFP4 differs)

E2M1 weights (1 sign + 2 exponent + 1 mantissa) represent
±{0, 0.5, 1, 1.5, 2, 3, 4, 6} — the element encoding shared by
[NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
and MXFP4. The two formats differ only in **block scaling**, which in this
architecture lives on the host:

| | NVFP4 | MXFP4 (OCP MX) |
|---|---|---|
| Element type | E2M1 | E2M1 |
| Block size | **16** | 32 |
| Block scale | **E4M3 (FP8)** | E8M0 (power of 2) |
| Tensor scale | FP32 | — |

NVFP4's smaller blocks isolate outliers better and its FP8 scales quantize
far finer than powers of two — which is why it's the more accurate format,
especially for LLMs. The chip computes raw E2M1 products in the x2 integer
domain, exactly; the host applies whichever block-scaling scheme it wants
during dequantization, so the same silicon serves **both** formats. Because
the accumulators are exact, the host can apply per-block scales to bit-exact
partial sums (a K=16 NVFP4 block is exactly four K=4 tiles) with no
accumulated rounding from the hardware.

### Two low-bit recipes in one chip

The RUN flag selects how the 4-bit value operand decodes:

| Mode | Memory A (2-bit) | Memory B (4-bit) | Recipe |
|------|------------------|------------------|--------|
| `m=0` | ternary activations | E2M1 weights | NVFP4/MXFP4 weights (host block scales) |
| `m=1` | ternary/binary weights | INT4 activations | Bonsai/BitNet-style (host FP16 group scales) |

The dot product is symmetric, so mode 1 just swaps operand roles — no wider
pipes, one extra 7-bit mux per PE. Mode 1's 2-bit ternary weight codes match
the deployed Bonsai ternary packing (2-bit slots); binary weights are the
subset that never uses the zero code. Activation functions are host-side —
they are only correct after cross-tile accumulation and bias.

### One PE, time-multiplexed across all 16 outputs

Originally a 4x4 output-stationary systolic array scaled up from the
silicon-proven [Mini-TPU v2](https://github.com/MILOUDIAS/IEEE_ttsky_mini_tpu_spi)
(operand memories, skewed 10-cycle wavefront). Measuring real synthesis
showed the 16 PEs' registers and replicated decode/mux-add logic were the
dominant cost — for parallelism the SPI-bound interface never needed: a
RUN's ~1500-cycle SPI load time dwarfs any plausible compute latency. So
the array became a single PE, sequenced by a `(cur_row, cur_col, step)`
controller through all 16 outputs, row-major, 4 accumulate cycles + 1
commit cycle each:

```
RUN issued -> for (row,col) in 16 outputs, row-major:
                for step in 0..3: acc += (mode ? int4 : e2m1)(W[col][step]) * ternary(A[row][step])  (4 cycles)
                result_mem[row][col] <= acc; acc <= 0                                                  (1 commit cycle)
              ready_to_send
```

~81 cycles total — still under 6% of the SPI load time, so the 16x
serialization is free. `pe.v` is byte-for-byte unchanged; only the
execution strategy (spatial -> temporal) and the memory read ports (4
concurrent -> 1 each, since there's no more skewed wavefront to feed)
changed. A bonus: the old design needed a `gl_preheat` throwaway RUN in
gate-level tests to flush X from `pe.v`'s no-reset pipeline registers,
because neighboring PEs read them; with one PE and its pass-through ports
unconnected, those registers are dead and the preheat is gone too.
`C = A(4x4) x W(4x4)` is exact in 7-bit accumulators (max |C| = 48), K=4
divides the NVFP4 16-element block exactly. Verified bit-exact against the
same independent golden model the parallel array used.

### SPI instruction set (16 bits, LSB-first; SCLK <= clk/6)

| Instruction | Format (binary)        | Description |
|-------------|------------------------|-------------|
| `LOAD A`    | `10 0 rr 0ee 000000tt` | Ternary activation into row `r`, element `e` |
| `LOAD B`    | `10 1 cc 0kk 0000wwww` | E2M1 nibble into column `c`, step `k` |
| `RUN`       | `01 m 0000000000000`   | Clear accumulators, run all 16 outputs on one PE (~81 cycles); `m`=0 E2M1 weights, `m`=1 INT4 mode (Bonsai) |
| `STORE`     | `11 0 rr cc 000000000` | C[r][c] as sign-extended byte on `uo_out` |

Pins: `ui[0]`=MOSI, `ui[1]`=CS, `ui[2]`=SCLK; `uo_out`=result byte;
`uio[1]`=ready. The SPI is receive-only — results are read via STORE on
`uo_out`, so the reference's MISO readback stream is omitted (area).

## File structure

```
src/
  project.v     # Top-level TT module (tt_um_kashif_fp4_ternary_tpu)
  tpu.v         # Core: control + memories + ONE PE + result memory + result mux
  spi.v         # SPI instruction receiver, 16-bit, receive-only
  control.v     # LOAD/RUN/STORE decode, (row,col,step) sequencer
  memory_a.v    # Activations: 4x4 ternary (2-bit), single-port read
  memory_b.v    # Weights: 4x4 E2M1 nibbles, single-port read
  result_mem.v  # 16 x 7-bit result store, addressed by (row,col)
  pe.v          # E2M1 decode + ternary mux-add MAC (one instance, reused)
test/
  tb.v          # Verilog testbench (GL_TEST compatible)
  test.py       # 7 cocotb tests with independent golden model
  Makefile      # icarus/cocotb build
info.yaml       # TT metadata: 1x2 tile, 5 MHz, SKY130A
```

## Verification

7 cocotb tests drive the SPI interface like an external host and compare all
16 results against an independent golden model:

| Test | Description |
|------|-------------|
| `test_known_matmul` | Hand-checked matmul, mixed E2M1 values |
| `test_ternary_semantics` | +1 adds, -1 subtracts, 0 skips |
| `test_int4_mode` | INT4 decode mode incl. discriminator nibbles (0x8: -0 vs -8), mode latching |
| `test_not_degenerate` | Equal-sum activations must differ (guards against w*sum collapse) |
| `test_run_clears_accumulators` | Back-to-back RUNs don't double |
| `test_negative_zero` | E2M1 -0 behaves as exact zero |
| `test_random` | 12 randomized full-coverage trials (random mode) |

## Target

- **Shuttle**: TTSKY26c (SkyWater SKY130A)
- **Tile**: 1x2 (2 tiles of ~167x108 um) — measured 40.7% GPL / 35.3%
  effective utilization (down from ~64% for the original 4x4 parallel
  array); a 1x1 attempt was tried and correctly failed detailed placement
  at ~70.6% effective (see REPORT.md §4)
- **Clock**: 5 MHz (SPI SCLK <= 833 kHz)

## References

- [NVFP4: NVIDIA Blackwell format](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
- [OCP Microscaling (MX) Formats spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- [Ternary Weight Networks (Li et al. 2016)](https://arxiv.org/abs/1605.04711)
- [Mini-TPU v2](https://github.com/MILOUDIAS/IEEE_ttsky_mini_tpu_spi) — architecture and SPI protocol base
- [Companion design: Int7+1 Sparse Mini-TPU](https://github.com/kashif/kashif-int7-sparse-tpu)
- [TT HDL Guide](https://tinytapeout.com/hdl/) / [TT Tech Specs](https://tinytapeout.com/specs/)

## What is Tiny Tapeout?

Tiny Tapeout is an educational project that aims to make it easier and cheaper than ever to get your digital and analog designs manufactured on a real chip. To learn more and get started, visit https://tinytapeout.com.
