// SPDX-License-Identifier: Apache-2.0
#include "edge_c_kernels.h"

#include <math.h>
#include <stdio.h>

int main(void) {
    float left[17];
    float right[17];
    float output[17];
    size_t i;
    int repeat;
    for (i = 0; i < 17; ++i) {
        left[i] = (float)i - 8.0f;
        right[i] = 0.5f * (float)i;
    }
    for (repeat = 0; repeat < 1000; ++repeat) {
        if (edge_c_add_f32(left, right, output, 17) != 0 ||
            edge_c_mul_f32(left, right, output, 17) != 0 ||
            edge_c_relu_f32(left, output, 17) != 0) {
            fprintf(stderr, "unexpected C kernel error\n");
            return 1;
        }
    }
    for (i = 0; i < 17; ++i) {
        float expected = left[i] > 0.0f ? left[i] : 0.0f;
        if (fabsf(output[i] - expected) > 1e-6f) {
            fprintf(stderr, "C kernel mismatch at %zu\n", i);
            return 1;
        }
    }
    if (edge_c_add_f32(NULL, NULL, NULL, 1) != -1) {
        fprintf(stderr, "null argument was not rejected\n");
        return 1;
    }
    puts("optional C kernels ASan smoke: PASS");
    return 0;
}
