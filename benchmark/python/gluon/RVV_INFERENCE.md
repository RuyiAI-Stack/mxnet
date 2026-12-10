# VGG16, ResNet-50 and MobileNetV1 CPU inference

The model runner uses MXNet 1.9.1's own Gluon model zoo (vgg16, resnet50_v1,
mobilenet1.0), CPU Symbol/Module and synchronized SoftmaxOutput path from
benchmark_gluon.py. It adds reproducible seeded FP32 parameters and inputs,
functional checks, complete output evidence, and an optional measured-loop
perf attachment. There is no model accuracy claim for these untrained fixtures.

Examples from the source root, with MXNet 1.9.1 installed:

    python3 benchmark/python/gluon/mxnet_model_inference.py --model vgg16 \
        --mode functional --output vgg16.functional.json
    python3 benchmark/python/gluon/mxnet_model_inference.py --model resnet50 \
        --mode benchmark --output resnet50.benchmark.json
    python3 benchmark/python/gluon/mxnet_model_inference.py --model mobilenetv1 \
        --mode benchmark --output mobilenetv1.benchmark.json

All use (1,3,224,224), float32 and seed 20261009. Benchmark defaults:
10 warmups and 20/50/200 forwards respectively. Initialization, functional
checks and warmup are outside the performance window. The evidence contains
the full classification probabilities, input and actual parameter digests.

## RVV kernels (v1.9.1)

When compiling the CPU library with RVV 1.0 enabled (-march=rv64gcv), native
dense float32 ReLU and Activation(relu) write/write-inplace paths dispatch
to the length-agnostic ReluF32 kernel. Native valid unpadded NCHW 2x2,
stride-2 max pooling with even input dimensions dispatches to
MaxPool2x2RowF32. Other data types, sparse dispatch, write requests,
pooling layouts/shapes and all gradients retain their original paths.
Large activations use the framework's recommended OpenMP thread budget.
ARM and scalar RISC-V continue using the original registrations.

Kernel boundary test (native RVV hardware or QEMU for correctness only):

    riscv64-linux-gnu-g++ -std=c++11 -O2 -march=rv64gcv -mabi=lp64d \
        -static -I. tests/rvv/test_inference_kernels.cc -o test_inference_kernels
    qemu-riscv64 -cpu rv64,v=true,vlen=128,elen=64,vext_spec=v1.0 ./test_inference_kernels

Run tests/python/unittest/test_rvv_inference.py on scalar and RVV builds;
it checks NaN payload/zero semantics, nonmultiple vector lengths, in-place
ReLU, other dtypes, pooling fallback and backward. Build without oneDNN for
the RVV dispatch test (do not replace the existing vendor dispatch).

Actual native RISC-V/ARM speedups are to be measured on matched hardware after
merging. QEMU validates correctness only, not performance.
