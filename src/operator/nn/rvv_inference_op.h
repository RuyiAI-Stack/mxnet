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
#ifndef MXNET_OPERATOR_NN_RVV_INFERENCE_OP_H_
#define MXNET_OPERATOR_NN_RVV_INFERENCE_OP_H_

#if defined(__riscv_vector)
#include <algorithm>
#include <mxnet/op_attr_types.h>
#include "./rvv_inference_kernels.h"
#include "../mxnet_op.h"

namespace mxnet {
namespace op {
namespace rvv {

inline bool TryRelu(const std::vector<TBlob>& inputs,
                    const std::vector<OpReqType>& req,
                    const std::vector<TBlob>& outputs) {
  if (inputs.size() != 1 || outputs.size() != 1 || req.size() != 1 ||
      inputs[0].type_flag_ != mshadow::kFloat32 ||
      outputs[0].type_flag_ != mshadow::kFloat32 ||
      inputs[0].Size() != outputs[0].Size() ||
      !inputs[0].CheckContiguous() || !outputs[0].CheckContiguous() ||
      (req[0] != kWriteTo && req[0] != kWriteInplace)) {
    return false;
  }
  const size_t count = inputs[0].Size();
  const float* input = inputs[0].dptr<float>();
  float* output = outputs[0].dptr<float>();
  if (count == 0) return true;
  const int threads = engine::OpenMP::Get()->GetRecommendedOMPThreadCount();
  // Avoid a parallel launch for small activations; use the framework's
  // recommended thread count for sufficiently large independent chunks.
  if (threads < 2 || count / static_cast<size_t>(threads) < 32768) {
    ReluF32(input, output, count);
  } else {
    const size_t length = (count + threads - 1) / threads;
    #pragma omp parallel for num_threads(threads)
    for (int i = 0; i < threads; ++i) {
      const size_t begin = static_cast<size_t>(i) * length;
      if (begin < count) {
        ReluF32(input + begin, output + begin, std::min(length, count - begin));
      }
    }
  }
  return true;
}

}  // namespace rvv
}  // namespace op
}  // namespace mxnet
#endif  // __riscv_vector

#endif  // MXNET_OPERATOR_NN_RVV_INFERENCE_OP_H_
