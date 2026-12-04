#include "stable/at_facade.h"
#include "stable/exec.h"

namespace {
using torch::stable::Tensor;
using namespace fla_npu_stable::stable;
constexpr const char* kSchemaGlmVerifyPostConv =
    "npu_glm_kda_verify_post_conv(Tensor qkv, Tensor raw, Tensor gate, Tensor beta, Tensor a_log, Tensor bias, Tensor gamma, "
    "Tensor state, Tensor starts, Tensor pages, Tensor(a!) correction, Tensor(b!) raw_key, Tensor(c!) decay, "
    "Tensor(d!) key, float lower, float eps, int stream) -> Tensor";

Tensor run_glm_kda_verify_post_conv(Tensor qkv, Tensor raw, Tensor gate, Tensor beta, Tensor a_log, Tensor bias,
    Tensor gamma, Tensor state, Tensor starts, Tensor pages, Tensor correction, Tensor raw_key, Tensor decay,
    Tensor key, double lower, double eps, int64_t stream)
{
    constexpr int64_t kWidth = 128;
    auto view = meta_of(state);
    if (view.ndim != 4 || view.sizes[0] <= 0 || view.sizes[0] > INT32_MAX ||
        view.sizes[1] <= 0 || view.sizes[1] > INT32_MAX / 384 ||
        view.sizes[2] != kWidth || view.sizes[3] != kWidth ||
        view.strides[1] != kWidth * kWidth || view.strides[2] != kWidth || view.strides[3] != 1) {
        throw std::invalid_argument("expected checkpoint [M,N,128,128] with contiguous head matrices");
    }
    if (view.scalar_type != at_shim::kFloat && view.scalar_type != at_shim::kBFloat16) {
        throw std::invalid_argument("expected a BF16 or FP32 checkpoint");
    }
    const auto item_size = element_size(view.scalar_type);
    const int64_t alignment = 32 / item_size;
    const int64_t packed_page = view.sizes[1] * kWidth * kWidth;
    const int64_t stride = view.strides[0];
    const int64_t remaining = view.storage_numel - view.storage_offset;
    if (stride < packed_page || stride % alignment || view.storage_offset % alignment ||
        remaining < packed_page || view.sizes[0] - 1 > (remaining - packed_page) / stride) {
        throw std::invalid_argument("checkpoint pages must be non-overlapping and 32-byte aligned within storage");
    }
    // Describe the physical span as a contiguous alias so ACLNN never needs to
    // materialize the input. The kernel reads only the head matrices in each page.
    view.data = static_cast<uint8_t*>(view.data) + view.storage_offset * item_size;
    view.storage_offset = 0;
    view.ndim = 1;
    view.sizes = {(view.sizes[0] - 1) * stride + packed_page};
    view.strides = {1};
    view.contiguous = true;
    const auto input = meta_of(qkv);
    auto gated = allocate_like(meta_of(raw));
    FLA_STABLE_EXEC("aclnnGlmKdaVerifyPostConv", input, stream, nd_tensor(input), nd_tensor(meta_of(raw)),
        nd_tensor(meta_of(gate)), nd_tensor(meta_of(beta)), nd_tensor(meta_of(a_log)), nd_tensor(meta_of(bias)),
        nd_tensor(meta_of(gamma)), nd_tensor(view), nd_tensor(meta_of(starts)), nd_tensor(meta_of(pages)),
        nd_out_tensor(meta_of(correction)), nd_out_tensor(meta_of(raw_key)), nd_out_tensor(meta_of(decay)),
        nd_out_tensor(meta_of(key)), scalar(lower), scalar(eps), scalar(stride), nd_out_tensor(meta_of(gated)));
    return gated;
}
}
