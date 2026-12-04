add_op_to_compiled_list()

set(glm_kda_verify_post_conv_depends
    "fla/ops/ascendc/kda/glm_kda_verify_fused"
    CACHE STRING "Kernel source dependencies for glm_kda_verify_post_conv" FORCE)

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE glm_kda_verify_post_conv_def.cpp)
endif()
add_modules_sources(OPTYPE glm_kda_verify_post_conv ACLNNTYPE aclnn)
