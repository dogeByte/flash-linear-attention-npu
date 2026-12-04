#define GLM_KDA_VERIFY_POST_CONV_TILING
#include "../../glm_kda_verify_fused/op_host/glm_kda_verify_fused_tiling.cpp"
#undef GLM_KDA_VERIFY_POST_CONV_TILING

namespace {
int64_t ResolveCheckpoint(gert::TilingContext *ctx, int64_t span, int64_t &pageStride)
{
    const auto *stride = ctx->GetAttrs()->GetAttrPointer<int64_t>(2);
    const int64_t alignment = ctx->GetInputDesc(7)->GetDataType() == ge::DT_BF16 ? 16 : 8;
    const int64_t packedPage = pageStride;
    if (!stride || *stride < packedPage || *stride % alignment != 0 ||
        span < packedPage || (span - packedPage) % *stride != 0)
        return 0;
    pageStride = *stride;
    return 1 + (span - packedPage) / pageStride;
}
}
IMPL_OP_OPTILING(GlmKdaVerifyPostConv).Tiling(Tile<ResolveCheckpoint>).TilingParse<CompileInfo>(Prepare);
