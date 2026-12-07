add_test_target(test_extract LIBS extract_lib neural_vision LABELS CT)
add_test_target(test_extract_core_ut LIBS extractcore neural_vision common ${TEST_OPENCV_LIBS} OpenSSL::Crypto LABELS UT)

if(WIN32)
    add_dependencies(test_extract strikemamba_model neural_models)
    add_dependencies(test_extract_core_ut strikemamba_model neural_models)
    add_custom_command(TARGET test_extract POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:strikemamba_model>"
            "$<TARGET_FILE_DIR:test_extract>"
        COMMENT "Staging strikemamba_model.dll beside extract test binaries"
        VERBATIM
    )
    add_custom_target(stage_strikemamba_model_tests ALL
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:strikemamba_model>"
            "$<TARGET_FILE_DIR:test_extract>"
        DEPENDS strikemamba_model test_extract test_extract_core_ut
        COMMENT "Ensuring strikemamba_model.dll is up to date in test runtime directory"
        VERBATIM
    )
else()
    add_dependencies(test_extract neural_models_asset)
    add_dependencies(test_extract_core_ut neural_models_asset)
endif()

if(TARGET stage_neural_models_tests)
    add_dependencies(test_extract stage_neural_models_tests)
    add_dependencies(test_extract_core_ut stage_neural_models_tests)
endif()
if(TARGET stage_test_vision_ffnv)
    add_dependencies(test_extract stage_test_vision_ffnv)
    add_dependencies(test_extract_core_ut stage_test_vision_ffnv)
endif()
