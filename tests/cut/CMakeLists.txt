add_test_target(test_cut LIBS cut_lib neural_vision ${TEST_OPENCV_LIBS} LABELS CT)

if(TARGET stage_neural_models_tests)
    add_dependencies(test_cut stage_neural_models_tests)
endif()

if(NOT TARGET stage_test_vision_ffnv)
    file(GLOB _TEST_VISION_SHARDS CONFIGURE_DEPENDS
        "${PROJECT_SOURCE_DIR}/src/neural/model_assets/vision_v1.s*")
    list(SORT _TEST_VISION_SHARDS)
    if(_TEST_VISION_SHARDS)
        list(GET _TEST_VISION_SHARDS 0 _TEST_VISION_SRC)
        set(_TEST_VISION_STAGE_DIR
            "${TEST_RUNTIME_DIR}$<$<BOOL:${CMAKE_CONFIGURATION_TYPES}>:/$<CONFIG>>")
        add_custom_target(stage_test_vision_ffnv ALL
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_TEST_VISION_STAGE_DIR}"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${_TEST_VISION_SRC}"
                "${_TEST_VISION_STAGE_DIR}/test_vision_bundle.ffnv"
            DEPENDS "${_TEST_VISION_SRC}"
            COMMENT "Staging test_vision_bundle.ffnv for --neural-model CLI override tests"
            VERBATIM
        )
    else()
        add_custom_target(stage_test_vision_ffnv)
    endif()
endif()

add_dependencies(test_cut stage_test_vision_ffnv)
