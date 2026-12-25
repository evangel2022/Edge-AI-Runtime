// SPDX-License-Identifier: Apache-2.0
#include "edge_c_kernels.h"

const char *edge_c_kernels_version(void) {
    return "0.1.0";
}

int edge_c_add_f32(const float *left, const float *right, float *output, size_t count) {
    size_t index;
    if (count == 0u) {
        return 0;
    }
    if (left == NULL || right == NULL || output == NULL) {
        return -1;
    }
    for (index = 0u; index < count; ++index) {
        output[index] = left[index] + right[index];
    }
    return 0;
}

int edge_c_mul_f32(const float *left, const float *right, float *output, size_t count) {
    size_t index;
    if (count == 0u) {
        return 0;
    }
    if (left == NULL || right == NULL || output == NULL) {
        return -1;
    }
    for (index = 0u; index < count; ++index) {
        output[index] = left[index] * right[index];
    }
    return 0;
}

int edge_c_relu_f32(const float *input, float *output, size_t count) {
    size_t index;
    if (count == 0u) {
        return 0;
    }
    if (input == NULL || output == NULL) {
        return -1;
    }
    for (index = 0u; index < count; ++index) {
        /* ONNX-style max(0, x). NaN is unordered and maps to +0.0f, matching
         * the safe Rust CPU kernel. */
        output[index] = input[index] > 0.0f ? input[index] : 0.0f;
    }
    return 0;
}

