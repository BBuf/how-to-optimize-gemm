# x86 GEMM harness

The historical x86 measurements used an Intel Xeon E5-2678 v3 at 2.50 GHz. Build on x86 Linux with a C++ compiler that accepts the AVX and FMA flags in the [Makefile](Makefile).

```sh
make
./unit_test > gemm-results.txt
```

The [driver](test_matrix_multiply.cpp) computes a reference output, then tries the selected kernel 20 times at each square matrix size (40 to 480 in steps of 40). Each line gives the size, GFLOP/s from the fastest trial, and the maximum absolute difference from the reference. To switch variants, change both the selected header and the timed function call in the driver. [Variant measurements](../../README.md)
