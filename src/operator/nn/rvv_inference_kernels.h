/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
#ifndef MXNET_OPERATOR_NN_RVV_INFERENCE_KERNELS_H_
#define MXNET_OPERATOR_NN_RVV_INFERENCE_KERNELS_H_

#if defined(__riscv_vector)
#include <riscv_vector.h>
#include <cstddef>

namespace mxnet {
namespace op {
namespace rvv {

// Keep NaN payloads and map nonpositive values (including -0) to +0,
// matching mshadow_op::relu. Supports in-place, length-agnostic execution.
__attribute__((noinline)) inline void ReluF32(const float* input, float* output, size_t count) {
  while (count != 0) {
    const size_t vl = __riscv_vsetvl_e32m4(count);
    const vfloat32m4_t x = __riscv_vle32_v_f32m4(input, vl);
    const vbool8_t nonpositive = __riscv_vmfle_vf_f32m4_b8(x, 0.0f, vl);
    const vfloat32m4_t y = __riscv_vfmerge_vfm_f32m4(x, 0.0f, nonpositive, vl);
    __riscv_vse32_v_f32m4(output, y, vl);
    input += vl;
    output += vl;
    count -= vl;
  }
}

// Each output is an unpadded 2x2 window with stride 2. Keep the original
// row-major strict comparison order, including ties and all-NaN windows.
__attribute__((noinline)) inline void MaxPool2x2RowF32(const float* top,
                                                       const float* bottom,
                                                       float* output,
                                                       size_t count,
                                                       float initial) {
  constexpr ptrdiff_t stride = 2 * sizeof(float);
  while (count != 0) {
    const size_t vl = __riscv_vsetvl_e32m4(count);
    vfloat32m4_t result = __riscv_vfmv_v_f_f32m4(initial, vl);
    const float* taps[] = {top, top + 1, bottom, bottom + 1};
    for (const float* tap : taps) {
      const vfloat32m4_t value = __riscv_vlse32_v_f32m4(tap, stride, vl);
      const vbool8_t gt = __riscv_vmfgt_vv_f32m4_b8(value, result, vl);
      result = __riscv_vmerge_vvm_f32m4(result, value, gt, vl);
    }
    __riscv_vse32_v_f32m4(output, result, vl);
    top += 2 * vl;
    bottom += 2 * vl;
    output += vl;
    count -= vl;
  }
}

}  // namespace rvv
}  // namespace op
}  // namespace mxnet
#endif  // __riscv_vector

#endif  // MXNET_OPERATOR_NN_RVV_INFERENCE_KERNELS_H_
