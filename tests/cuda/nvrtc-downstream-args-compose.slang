//TEST:SIMPLE(filecheck=SM86): -target ptx -entry computeMain -capability cuda_sm_8_0 -Xnvrtc --gpu-architecture=compute_86
//TEST:SIMPLE(filecheck=SM86NOFMAD): -target ptx -entry computeMain -capability cuda_sm_8_0 -Xnvrtc --fmad=false -Xnvrtc --gpu-architecture=compute_86

// Same-tool NVRTC arguments must compose rather than override: an unrelated NVRTC flag added
// alongside an explicit architecture must not change the architecture NVRTC targets, and both
// flags must reach NVRTC (with --fmad=false the multiply-add emits mul/add instead of
// `fma.rn.f32`). Use established architectures so this test does not need the latest CUDA
// toolkit. Require empty diagnostics: newer NVRTC accepts duplicate architecture options with a
// warning, while older NVRTC rejects them.
//
// This pins the single-option-set case the CLI can express. The cross-level case -- a
// session-level NVRTC argument plus an unrelated NVRTC argument added through linkWithOptions,
// which TargetProgram merges from two option sets -- is covered by
// tools/slang-unit-test/unit-test-nvrtc-downstream-args-compose.cpp, because the CLI test
// harness cannot add link-time component options.

RWStructuredBuffer<float> outputBuffer;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    float a = outputBuffer[0];
    float b = outputBuffer[1];
    outputBuffer[tid.x] = a * b + outputBuffer[2];
}

// SM86: result code = 0
// SM86-NEXT: standard error = {
// SM86-NEXT: }
// SM86: .target sm_86
// SM86: fma.rn.f32

// SM86NOFMAD: result code = 0
// SM86NOFMAD-NEXT: standard error = {
// SM86NOFMAD-NEXT: }
// SM86NOFMAD: .target sm_86
// SM86NOFMAD-NOT: fma.rn.f32
