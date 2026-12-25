// SPDX-License-Identifier: Apache-2.0
#ifndef EDGE_C_KERNELS_H
#define EDGE_C_KERNELS_H

#include <stddef.h>

#if defined(_WIN32) && defined(EDGE_C_KERNELS_BUILD)
#define EDGE_C_KERNEL_API __declspec(dllexport)
#elif defined(_WIN32)
#define EDGE_C_KERNEL_API __declspec(dllimport)
#elif defined(__GNUC__)
#define EDGE_C_KERNEL_API __attribute__((visibility("default")))
#else
#define EDGE_C_KERNEL_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Optional standalone C11 kernels. They are NOT linked into the default P0
 * CPU backend; the safe Rust kernels remain the reference implementation.
 *
 * All functions return 0 on success and -1 for invalid arguments. A count of
 * zero succeeds even with null pointers. Inputs and output may alias.
 */
EDGE_C_KERNEL_API const char *edge_c_kernels_version(void);
EDGE_C_KERNEL_API int edge_c_add_f32(const float *left, const float *right,
                                     float *output, size_t count);
EDGE_C_KERNEL_API int edge_c_mul_f32(const float *left, const float *right,
                                     float *output, size_t count);
EDGE_C_KERNEL_API int edge_c_relu_f32(const float *input, float *output,
                                      size_t count);

#ifdef __cplusplus
}
#endif

#endif /* EDGE_C_KERNELS_H */

