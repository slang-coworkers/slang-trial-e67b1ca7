// unit-test-nvrtc-downstream-args-compose.cpp

#include "slang-com-ptr.h"
#include "slang.h"
#include "unit-test/slang-unit-test.h"

#include <string.h>

using namespace Slang;

// linkWithOptions stores the link-time options in the linked component's own option set, which
// TargetProgram then merges with the target/session option sets. Same-tool downstream argument
// lists must compose across those levels: an unrelated link-time `nvrtc` flag must not discard a
// session-level `nvrtc` argument, and a session-level `nvrtc` flag must not discard a link-time
// one. Both directions are observable in the emitted PTX: `--gpu-architecture` sets the `.target`
// directive, and `--fmad=false` removes `fma.rn.f32` from a multiply-add. NVRTC compiles to PTX
// without a GPU, so the test only needs a loadable NVRTC; otherwise it reports Ignored.

// The kernel has a float multiply-add so nvrtc `--fmad` (fused-multiply-add contraction) changes
// the emitted PTX, making the flag an observable code-generation input rather than an inert
// string.
static const char* kKernel = R"(
RWStructuredBuffer<float> outputBuffer;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    float a = outputBuffer[0];
    float b = outputBuffer[1];
    outputBuffer[tid.x] = a * b + outputBuffer[2];
}
)";

// Compile kKernel to PTX. The target requests capability `_cuda_sm_8_0`, the session carries one
// session-level `nvrtc` downstream argument (`sessionArg`), and the link is made through
// linkWithOptions with one link-time `nvrtc` downstream argument (`linkArg`). Returns the emitted
// PTX text, or fails if any step reports an error.
static SlangResult compileToPTX(
    slang::IGlobalSession* globalSession,
    const char* sessionArg,
    const char* linkArg,
    String& outPTX)
{
    slang::CompilerOptionEntry capability = {};
    capability.name = slang::CompilerOptionName::Capability;
    capability.value.kind = slang::CompilerOptionValueKind::Int;
    capability.value.intValue0 = globalSession->findCapability("_cuda_sm_8_0");

    slang::TargetDesc targetDesc = {};
    targetDesc.format = SLANG_PTX;
    targetDesc.compilerOptionEntries = &capability;
    targetDesc.compilerOptionEntryCount = 1;

    slang::CompilerOptionEntry sessionDownstreamArg = {};
    sessionDownstreamArg.name = slang::CompilerOptionName::DownstreamArgs;
    sessionDownstreamArg.value.kind = slang::CompilerOptionValueKind::String;
    sessionDownstreamArg.value.stringValue0 = "nvrtc";
    sessionDownstreamArg.value.stringValue1 = sessionArg;

    slang::SessionDesc sessionDesc = {};
    sessionDesc.targetCount = 1;
    sessionDesc.targets = &targetDesc;
    sessionDesc.compilerOptionEntries = &sessionDownstreamArg;
    sessionDesc.compilerOptionEntryCount = 1;

    ComPtr<slang::ISession> session;
    SLANG_RETURN_ON_FAIL(globalSession->createSession(sessionDesc, session.writeRef()));

    ComPtr<slang::IBlob> diagnosticBlob;
    auto module =
        session->loadModuleFromSourceString("m", "m.slang", kKernel, diagnosticBlob.writeRef());
    if (!module)
        return SLANG_FAIL;

    ComPtr<slang::IEntryPoint> entryPoint;
    module->findAndCheckEntryPoint(
        "computeMain",
        SLANG_STAGE_COMPUTE,
        entryPoint.writeRef(),
        diagnosticBlob.writeRef());
    if (!entryPoint)
        return SLANG_FAIL;

    slang::IComponentType* components[] = {module, entryPoint.get()};
    ComPtr<slang::IComponentType> compositeProgram;
    SLANG_RETURN_ON_FAIL(session->createCompositeComponentType(
        components,
        SLANG_COUNT_OF(components),
        compositeProgram.writeRef(),
        diagnosticBlob.writeRef()));

    slang::CompilerOptionEntry linkDownstreamArg = {};
    linkDownstreamArg.name = slang::CompilerOptionName::DownstreamArgs;
    linkDownstreamArg.value.kind = slang::CompilerOptionValueKind::String;
    linkDownstreamArg.value.stringValue0 = "nvrtc";
    linkDownstreamArg.value.stringValue1 = linkArg;

    ComPtr<slang::IComponentType> linkedProgram;
    SLANG_RETURN_ON_FAIL(compositeProgram->linkWithOptions(
        linkedProgram.writeRef(),
        1,
        &linkDownstreamArg,
        diagnosticBlob.writeRef()));

    ComPtr<slang::IBlob> code;
    SlangResult result =
        linkedProgram->getEntryPointCode(0, 0, code.writeRef(), diagnosticBlob.writeRef());
    if (diagnosticBlob)
    {
        String diagnostics((const char*)diagnosticBlob->getBufferPointer());
        if (diagnostics.getLength() != 0)
            return SLANG_FAIL;
    }
    SLANG_RETURN_ON_FAIL(result);
    if (!code)
        return SLANG_FAIL;

    outPTX = String(
        UnownedStringSlice((const char*)code->getBufferPointer(), (size_t)code->getBufferSize()));
    return SLANG_OK;
}

SLANG_UNIT_TEST(nvrtcDownstreamArgsComposeAcrossLevels)
{
    auto globalSession = unitTestContext->slangGlobalSession;

    if (SLANG_FAILED(globalSession->checkPassThroughSupport(SLANG_PASS_THROUGH_NVRTC)))
    {
        SLANG_IGNORE_TEST;
    }

    // A session-level architecture selection must survive adding an unrelated link-time flag.
    {
        String ptx;
        SLANG_CHECK_ABORT(SLANG_SUCCEEDED(
            compileToPTX(globalSession, "--gpu-architecture=compute_86", "--fmad=false", ptx)));
        // The session's architecture argument reached NVRTC, overriding the capability-derived
        // sm_80.
        SLANG_CHECK_ABORT(ptx.indexOf(".target sm_86") != Index(-1));
        // The link-time argument reached NVRTC too, so the multiply-add is not contracted.
        SLANG_CHECK_ABORT(ptx.indexOf("fma.rn.f32") == Index(-1));
    }

    // The mirrored case: a session-level flag must survive adding a link-time architecture.
    {
        String ptx;
        SLANG_CHECK_ABORT(SLANG_SUCCEEDED(
            compileToPTX(globalSession, "--fmad=false", "--gpu-architecture=compute_86", ptx)));
        SLANG_CHECK_ABORT(ptx.indexOf(".target sm_86") != Index(-1));
        SLANG_CHECK_ABORT(ptx.indexOf("fma.rn.f32") == Index(-1));
    }
}
