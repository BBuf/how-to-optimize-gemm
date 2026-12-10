# Reading CPU GEMM implementations

## From a scalar loop to a packed microkernel

- [OpenBLAS GEMM 从零入门](https://zhuanlan.zhihu.com/p/65436463) follows a naive multiply through C loop changes, SIMD and a BLIS-style kernel. Compare its register tile with the sixteen accumulators in this repository's [4 × 4 scalar kernel](../x86/src/MMult_4x4_6.h).
- [如何优化 CPU GEMM？](https://www.zhihu.com/question/579228021/answer/1972617809738564948) compares transpose, loop interchange and further optimizations using successive SGEMM implementations. Compare which input is contiguous in each loop order before looking at the timings.
- [GEMM caching](https://zhuanlan.zhihu.com/p/69700540) follows zigzag packing through a microkernel and chooses cache block sizes on an RK3399. Look at which panel gets packed once and reused by the outer loops in [the packed x86 implementation](../x86/src/MMult_4x4_13.h).
- [GotoBLAS 论文精读与公式推导](https://zhuanlan.zhihu.com/p/2062993686858880074) works from the naive multiply to the cache and TLB constraints behind the panel dimensions. Use it to reason about why a larger block can make GEMM slower.
- [ARMv7 4×4 kernel 懒人优化小实践](https://zhuanlan.zhihu.com/p/333799799) tests alternative load instructions on a Raspberry Pi 3B running a 32-bit OS. This is the companion experiment for the final kernels in [armv7a/src](../armv7a/src).
- [OpenBLAS 项目与矩阵乘法优化](https://zhuanlan.zhihu.com/p/546901963) preserves a 2017 talk and Q&A about the library and how optimized kernels are developed. Read it for the design decisions behind the small kernels reproduced here.

## Explain a timing result

- [浮点峰值那些事儿](https://zhuanlan.zhihu.com/p/28226956) calculates theoretical throughput for several CPU architectures and measures it with small benchmarks. Pair it with the [standalone x86 peak-throughput test](../x86/cpufp) before reporting a percentage of peak.
- [从 Roofline 模型看 CPU 矩阵乘法优化](https://zhuanlan.zhihu.com/p/655421318) revisits a NEON kernel one blocking decision at a time. Count the bytes transferred and the multiply-adds performed at each step.
- [Intel Top-down 示例：优化矩阵乘法性能](https://zhuanlan.zhihu.com/p/638172567) follows a baseline through huge pages and loop interchange, measuring how each change affects the bottleneck. It is a practical counter-based complement to GFLOP/s.
- [可以让深度学习编译器来指导算子优化吗](https://zhuanlan.zhihu.com/p/402445108) compares hand-picked blocks with a schedule found by TVM Ansor. Read the measured floating-point peak and inspect the generated schedule before comparing the two implementations.
