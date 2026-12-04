#define GLM_KDA_VERIFY_POST_CONV_KERNEL
#if __has_include("../../glm_kda_verify_fused/op_kernel/glm_kda_verify_fused.cpp")
#include "../../glm_kda_verify_fused/op_kernel/glm_kda_verify_fused.cpp"
#else
#include "../glm_kda_verify_fused/glm_kda_verify_fused.cpp"
#endif
#undef GLM_KDA_VERIFY_POST_CONV_KERNEL
