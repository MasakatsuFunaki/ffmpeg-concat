add_test_target(test_neural_vision_ut
    LIBS neural_vision common Boost::json ${TEST_OPENCV_LIBS} OpenSSL::Crypto ZLIB::ZLIB
    LABELS UT)

string(REPLACE "\\" "/" NEURAL_GOLDEN_VECTORS_FILE
    "${CMAKE_CURRENT_SOURCE_DIR}/golden_vectors.json")
target_compile_definitions(test_neural_vision_ut PRIVATE
    NEURAL_HAS_TRAINED_MODEL=$<BOOL:${NEURAL_HAS_TRAINED_MODEL}>
    NEURAL_GOLDEN_VECTORS_FILE="${NEURAL_GOLDEN_VECTORS_FILE}"
)

if(WIN32)
    add_dependencies(test_neural_vision_ut neural_models)
    add_custom_command(TARGET test_neural_vision_ut POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:neural_models>"
            "$<TARGET_FILE_DIR:test_neural_vision_ut>"
        COMMENT "Staging neural_models.dll beside neural test binaries"
        VERBATIM
    )
    add_custom_target(stage_neural_models_tests ALL
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:neural_models>"
            "$<TARGET_FILE_DIR:test_neural_vision_ut>"
        DEPENDS neural_models test_neural_vision_ut
        COMMENT "Ensuring neural_models.dll is up to date in test runtime directory"
        VERBATIM
    )
else()
    add_dependencies(test_neural_vision_ut neural_models_asset)
    add_custom_command(TARGET test_neural_vision_ut POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${NEURAL_MODELS_FFNV_FILE}"
            "$<TARGET_FILE_DIR:test_neural_vision_ut>/neural_models.ffnv"
        COMMENT "Staging neural_models.ffnv beside neural test binaries"
        VERBATIM
    )
    add_custom_target(stage_neural_models_tests ALL
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${NEURAL_MODELS_FFNV_FILE}"
            "$<TARGET_FILE_DIR:test_neural_vision_ut>/neural_models.ffnv"
        DEPENDS neural_models_asset test_neural_vision_ut
        COMMENT "Ensuring neural_models.ffnv is up to date in test runtime directory"
        VERBATIM
    )
endif()
