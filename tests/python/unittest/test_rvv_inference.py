# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.


import numpy as np
import mxnet as mx


def test_rvv_relu_and_activation_forward():
    bits = np.array([0x80000000, 0, 0x7fc01234, 0xffc05678, 0x7f800000,
                     0xff800000, 0xbf800000, 0x40000000], dtype=np.uint32)
    for length in (1, 7, 17, 129, 257, 4097, 262145):
        x = np.resize(bits, length).view(np.float32)
        expected = np.where(np.isnan(x) | (x > 0), x, np.float32(0)).view(np.uint32)
        input_data = mx.nd.array(x)
        for compute in (mx.nd.relu, lambda y: mx.nd.Activation(y, act_type='relu')):
            result = compute(input_data).asnumpy().view(np.uint32)
            np.testing.assert_array_equal(result, expected)
        in_place = mx.nd.array(x)
        mx.nd.relu(in_place, out=in_place)
        np.testing.assert_array_equal(in_place.asnumpy().view(np.uint32), expected)

    for dtype in ('float64', 'int32'):
        x = mx.nd.array([-3, 0, 1, 9], dtype=dtype)
        np.testing.assert_array_equal(mx.nd.relu(x).asnumpy(), [0, 0, 1, 9])

    x = mx.nd.array([-2.0, 0.0, 1.0, 3.0])
    x.attach_grad()
    with mx.autograd.record():
        y = mx.nd.relu(x)
    y.backward()
    np.testing.assert_array_equal(x.grad.asnumpy(), [0, 0, 1, 1])


def _reference_pool(x):
    n, c, h, w = x.shape
    y = np.full((n, c, h//2, w//2), -np.finfo(np.float32).max, dtype=np.float32)
    for dh, dw in ((0, 0), (0, 1), (1, 0), (1, 1)):
        v = x[:, :, dh::2, dw::2]
        y = np.where(v > y, v, y)
    return y


def test_rvv_max_pooling_forward_and_fallback():
    values = np.array([-0.0, 0.0, np.nan, -np.inf, np.inf, -1.0, 7.0], dtype=np.float32)
    for shape in ((1, 1, 2, 2), (1, 2, 4, 34), (2, 3, 8, 258), (1, 16, 64, 64)):
        x = np.resize(values, np.prod(shape)).reshape(shape).copy()
        x[0, 0, :2, :2] = np.nan
        y = mx.nd.Pooling(mx.nd.array(x), kernel=(2, 2), stride=(2, 2),
                         pad=(0, 0), pool_type='max').asnumpy()
        np.testing.assert_array_equal(y.view(np.uint32), _reference_pool(x).view(np.uint32))

    # Padding, odd size, non-max and backward continue through the normal path.
    x = mx.nd.array(np.arange(25, dtype=np.float32).reshape(1, 1, 5, 5))
    y = mx.nd.Pooling(x, kernel=(3, 3), stride=(2, 2), pad=(1, 1), pool_type='max')
    np.testing.assert_array_equal(y.asnumpy().reshape(3, 3),
                                  [[6, 8, 9], [16, 18, 19], [21, 23, 24]])
    x = mx.nd.array([[ [[1., 2.], [3., 4.]] ]])
    x.attach_grad()
    with mx.autograd.record():
        y = mx.nd.Pooling(x, kernel=(2, 2), stride=(2, 2), pool_type='max')
    y.backward()
    np.testing.assert_array_equal(x.grad.asnumpy().reshape(2, 2), [[0, 0], [0, 1]])
