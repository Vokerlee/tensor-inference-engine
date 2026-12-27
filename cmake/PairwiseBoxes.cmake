target_sources(
    tensor_inference_engine
    PRIVATE "${PROJECT_SOURCE_DIR}/src/pairwise_boxes.cu"
)

if(BUILD_TESTING)
    add_executable(pairwise_boxes_native tests/pairwise_boxes.cu)
    target_link_libraries(pairwise_boxes_native PRIVATE tensor_inference_engine)
    add_test(NAME pairwise_boxes_native COMMAND pairwise_boxes_native)
    set_tests_properties(pairwise_boxes_native PROPERTIES SKIP_RETURN_CODE 77)
endif()
