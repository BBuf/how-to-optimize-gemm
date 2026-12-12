#include <stdio.h>
#include <stdlib.h>
#include KERNEL_HEADER

/* Padding on every matrix. The second full-tile shape crosses
   both kc=128 and mc=256 in the blocked implementations. */
static int check_product(int m, int n, int k) {
    int lda = k + 8, ldb = n + 16, ldc = n + 24;
    float *a = calloc((size_t)m * lda, sizeof(*a));
    float *b = calloc((size_t)k * ldb, sizeof(*b));
    float *c = calloc((size_t)m * ldc, sizeof(*c));
    if (!a || !b || !c) exit(2);
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < lda; ++p)
            a[i * lda + p] = p < k ? ((3*i + p) % 7) - 3 : 61;
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < ldb; ++j)
            b[p * ldb + j] = j < n ? ((5*p + j) % 11) - 5 : 59;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < ldc; ++j)
            c[i * ldc + j] = j < n ? 3 : -97;

    KERNEL(m, n, k, a, lda, b, ldb, c, ldc);
    int correct = 1;
    for (int i = 0; i < m && correct; ++i) {
        for (int j = 0; j < ldc; ++j) {
            float expected = j < n ? 3 : -97;
            if (j < n)
                for (int p = 0; p < k; ++p)
                    expected += a[i * lda + p] * b[p * ldb + j];
            if (c[i * ldc + j] != expected) {
                fprintf(stderr, "%s: C(%d,%d) = %g, expected %g\n",
                        KERNEL_HEADER, i, j, c[i * ldc + j], expected);
                correct = 0;
                break;
            }
        }
    }
    free(a);
    free(b);
    free(c);
    return correct;
}

int main(void) {
    if (!check_product(8, 16, 12) || !check_product(264, 16, 132))
        return 1;
#ifdef CHECK_FRINGES
    for (int m = 1; m <= 9; ++m)
        for (int n = 1; n <= 9; ++n)
            if (!check_product(m, n, 7)) return 1;
    if (!check_product(259, 11, 131) || !check_product(5, 5, 0)) return 1;
#endif
    return 0;
}
