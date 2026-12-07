add_test_target(test_split LIBS split_lib concat_lib neural_vision ${TEST_OPENCV_LIBS} LABELS CT)

if(TARGET stage_neural_models_tests)
    add_dependencies(test_split stage_neural_models_tests)
endif()
if(TARGET stage_test_vision_ffnv)
    add_dependencies(test_split stage_test_vision_ffnv)
endif()
