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
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "src/operator/nn/rvv_inference_kernels.h"

using mxnet::op::rvv::ReluF32;
using mxnet::op::rvv::MaxPool2x2RowF32;

static float from_bits(uint32_t bits) {
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

static uint32_t bits(float x) {
  uint32_t value;
  std::memcpy(&value, &x, sizeof(x));
  return value;
}

static float value(size_t i) {
  switch (i % 11) {
    case 0: return -0.0f;
    case 1: return 0.0f;
    case 2: return INFINITY;
    case 3: return -INFINITY;
    case 4: return from_bits(0x7fc01234);
    case 5: return from_bits(0xffc05678);
    case 6: return -FLT_MAX;
    default: return static_cast<float>(static_cast<int>(i % 23) - 11);
  }
}

int main() {
  const std::vector<size_t> sizes = {0, 1, 7, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4097};
  for (size_t n : sizes) {
    std::vector<float> x(n), y(n + 2, 123.0f);
    for (size_t i = 0; i < n; ++i) x[i] = value(i);
    ReluF32(x.data(), y.data() + 1, n);
    assert(y.front() == 123.0f && y.back() == 123.0f);
    for (size_t i = 0; i < n; ++i) {
      float expected = std::isnan(x[i]) || x[i] > 0.0f ? x[i] : 0.0f;
      assert(bits(y[i + 1]) == bits(expected));
    }
    ReluF32(x.data(), x.data(), n);
    for (size_t i = 0; i < n; ++i) assert(bits(x[i]) == bits(y[i + 1]));

    std::vector<float> top(2 * n), bottom(2 * n), out(n + 2, 456.0f);
    for (size_t i = 0; i < 2 * n; ++i) {
      top[i] = value(i);
      bottom[i] = value(i + 3);
    }
    if (n >= 2) {
      top[0] = top[1] = bottom[0] = bottom[1] = from_bits(0x7fc01234);
      top[2] = -0.0f; top[3] = 0.0f; bottom[2] = 0.0f; bottom[3] = -0.0f;
    }
    MaxPool2x2RowF32(top.data(), bottom.data(), out.data() + 1, n, -FLT_MAX);
    assert(out.front() == 456.0f && out.back() == 456.0f);
    for (size_t i = 0; i < n; ++i) {
      float expected = -FLT_MAX;
      for (float v : {top[2*i], top[2*i+1], bottom[2*i], bottom[2*i+1]})
        if (v > expected) expected = v;
      assert(bits(out[i + 1]) == bits(expected));
    }
  }
  std::cout << "RVV float32 ReLU and max-pooling boundary checks passed\n";
}
