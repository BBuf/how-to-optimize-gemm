# How to optimize a row-major GEMM

This notebook follows a single-precision CPU matrix multiply from scalar loops through register blocking, SIMD and packing. It preserves the original x86, ARMv7-A and ARMv8-A experiments.

## What changed on the Xeon?

![Selected single-threaded x86 GEMM measurements in GFLOP/s, from 1.4 for the scalar baseline to 33.0 with packed inputs](docs/xeon-gemm.png)

The original notebook reports these rates for one thread on an Intel Xeon E5-2678 v3 at 2.50 GHz. The harness sweeps square matrices and reports each size separately. The historical summary does not identify the matrix size behind each headline value. [Original measurements](https://github.com/BBuf/how-to-optimize-gemm/blob/f535985fb95b60fc7f6ea66ba1bb9f5ddc9e8284/README.md) · [Test harness](x86/src/test_matrix_multiply.cpp)

| Read the change | What to look for | Historical GFLOP/s |
| --- | --- | ---: |
| [Scalar baseline](x86/src/MMult1.h) | One output entry at a time | 1.4 |
| [4 × 4 register tile](x86/src/MMult_4x4_6.h) | Keep sixteen partial sums in registers | 8.2 |
| [4 × 4 SSE](x86/src/MMult_4x4_10.h) | Update several outputs per instruction | 8.5 |
| [Cache blocking](x86/src/MMult_4x4_11.h) | Reuse a smaller part of the matrices | 8.5 |
| [Pack both inputs](x86/src/MMult_4x4_13.h) | Give the inner loop contiguous panels of A and B | 33.0 |

[Build and inspect the x86 output](x86/src/README.md). To follow the NEON versions, start in the [ARMv7-A](armv7a/src) or [ARMv8-A](armv8a/src) directory. The [original tables](https://github.com/BBuf/how-to-optimize-gemm/blob/f535985fb95b60fc7f6ea66ba1bb9f5ddc9e8284/README.md) keep those platforms separate.

## Check the row strides

Run `python3 tests/test_dot_strides.py` with a C compiler on Linux or macOS. It compiles the portable scalar and unrolled dot-product headers from each architecture directory. The cases compare the full output buffer against `C += A @ B`, including padded rows, nonzero initial C and complete tiles for the 1 × 4 and 4 × 4 kernels.

Run `bash tests/check_blocked.sh` on x86-64 or AArch64 to exercise the register-blocked, SIMD and packed tutorials. The larger product uses `M=264, N=16, K=132` and crosses the 256-row and 128-deep block boundaries. The earlier SIMD variants use complete tiles and aligned B rows. The packed v13 test also checks partial tiles under UBSan. Linux CI sets `SANITIZERS=address,undefined` to enable AddressSanitizer as well.

### Trace a partial 4 × 4 tile

In the [x86](x86/src/MMult_4x4_13.h), [ARMv7-A](armv7a/src/MMult_4x4_13.h) and [ARMv8-A](armv8a/src/MMult_4x4_13.h) v13 tutorials, the packers always read four rows of A or four columns of B. Passing a partial tile to either packer can cross a matrix boundary before the first multiply. For a 7 × 6 output, the kernel splits 42 cells into three disjoint regions.

| Region | Half-open row and column ranges | Cells | Implementation |
| --- | --- | ---: | --- |
| Interior | [0, 4) × [0, 4) | 16 | Packed SIMD |
| Right strip | [0, 4) × [4, 6) | 8 | Scalar dot products |
| Bottom strip | [4, 7) × [0, 6) | 18 | Scalar dot products including the corner |

The driver blocks K at 128. With K = 131 each region accumulates the first 128 terms and then the final three into the same C buffer. The test starts C at 3 and its padding at −97, so an overwritten partial sum, double-counted corner or stray store changes a checked value. It covers all 81 combinations of M and N from 1 to 9, a 259 × 11 output crossing both blocking boundaries, and K = 0.

The packed B workspace holds one four-column panel at a time, at most 4 × 128 floats. Each panel serves every complete row tile before the next panel reuses its space.

## References and status

The [CPU GEMM reading guide on Zhihu](docs/zhihu-reading.md) connects the x86 and ARM kernels above to worked examples of register blocking, packing, Roofline analysis and hardware-counter measurements.

These experiments reproduce and extend ideas from [BLISlab](https://github.com/flame/blislab) and [tpoisonooo's GEMM study](https://github.com/tpoisonooo/how-to-optimize-gemm). The ARMv7-A notes credit `MMult_4x4_19` and `MMult_4x4_20` to tpoisonooo. The bundled [CPU peak-throughput tool](x86/cpufp) is a separate microbenchmark. This is a historical CPU notebook. Recent GPU work lives in the [CUDA kernel notebook](https://github.com/BBuf/how-to-optim-algorithm-in-cuda).
