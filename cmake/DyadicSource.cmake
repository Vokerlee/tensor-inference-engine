target_sources(
    tensor_inference_engine
    PRIVATE
        "${PROJECT_SOURCE_DIR}/src/dyadic_source.cu"
        "${PROJECT_SOURCE_DIR}/src/dyadic_gather.cu"
)
