#!/usr/bin/env python3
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


"""Deterministic Gluon model-zoo forward-only CPU inference.

Uses the Symbol/Module CPU and SoftmaxOutput path of benchmark_gluon.py,
with deterministic shared fixtures, independent functional evidence, and
optional perf collection after the official ten-forward warmup.
"""
import argparse
import hashlib

import numpy as np
from vision_inference_common import (
    ITERATIONS, INPUT_SHAPE, TensorDigester, add_arguments, check_openblas,
    deterministic_input, fill_tensor, input_hash, run_inference, save_json,
)

UPSTREAM_MODELS = {"vgg16": "vgg16", "resnet50": "resnet50_v1",
                   "mobilenetv1": "mobilenet1.0"}


def initialize_parameters(mx, mod, seed, model):
    mod.init_params(initializer=mx.init.Zero())
    args, aux = mod.get_params()
    digest = TensorDigester()
    count = 0
    for group, parameters in (("arg", args), ("aux", aux)):
        for name, param in sorted(parameters.items()):
            key = f"{group}/{name}"
            array = np.empty(param.shape, dtype=np.float32)
            if name.endswith(("gamma", "moving_var", "running_var")):
                role = "one"
            elif name.endswith(("beta", "moving_mean", "running_mean")):
                role = "zero"
            elif name.endswith("weight"):
                role = "weight"
            elif name.endswith("bias"):
                role = "bias"
            else:
                raise ValueError(f"unexpected Gluon parameter {key}")
            fill_tensor(array, key, role, seed, weight_gain=0.7 if model == "resnet50" else 1.0)
            param[:] = array
            param.wait_to_read()
            digest.update(key, param.asnumpy())
            count += array.size
    mod.set_params(args, aux)
    mx.nd.waitall()
    if not count:
        raise ValueError("MXNet model has no parameters")
    return digest.hexdigest(), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    import mxnet as mx
    from mxnet.gluon.model_zoo.vision import get_model

    mx.random.seed(args.seed)
    ctx = mx.cpu()
    # Explicitly reset Gluon's auto-generated names in a fresh process; the
    # graph is the official 1.9.1 model, not a local layer approximation.
    net = get_model(UPSTREAM_MODELS[args.model], pretrained=False)
    symbol = mx.sym.SoftmaxOutput(net(mx.sym.var("data")), name="softmax")
    model_sha = hashlib.sha256(symbol.tojson().encode("utf-8")).hexdigest()
    mod = mx.mod.Module(symbol, context=ctx)
    mod.bind(for_training=False, inputs_need_grad=False,
             data_shapes=[("data", INPUT_SHAPE)])
    blas = check_openblas()
    weights_sha, count = initialize_parameters(mx, mod, args.seed, args.model)
    data = deterministic_input(args.seed)
    last_data = None
    batch = None

    def forward(value, collect=True):
        nonlocal last_data, batch
        if value is not last_data:
            batch = mx.io.DataBatch([mx.nd.array(value, ctx=ctx)], [])
            last_data = value
        mod.forward(batch, is_train=False)
        output, = mod.get_outputs()
        output.wait_to_read()
        return output.asnumpy() if collect else None

    result = run_inference(forward, data, args.mode,
                           args.iterations if args.iterations is not None else ITERATIONS[args.model],
                           args.warmup, args.perf_window, args.perf_scope, args.perf_cpus)
    save_json(args.output, {
        "schema_version": 1, "framework": "mxnet", "model": args.model,
        "upstream_model": UPSTREAM_MODELS[args.model], "framework_version": mx.__version__,
        "model_sha256": model_sha, "parameter_sha256": weights_sha,
        "parameter_count": count, "input_sha256": input_hash(data),
        "input_shape": list(INPUT_SHAPE), "dtype": "float32", "seed": args.seed,
        "fixture": "deterministic untrained parameters; inference correctness, not accuracy",
        "openblas": blas, **result,
    })
    print(f"PASSED: {args.model} {args.mode}, evidence={args.output}", flush=True)


if __name__ == "__main__":
    main()
