add_executable(split split.cpp)
target_link_libraries(split PRIVATE av_remux av_frame neural_vision)
target_compile_definitions(split PRIVATE ${PLATFORM_DEFS})
ffmpeg_tools_set_warnings(split)

if(WIN32)
    if(TARGET neural_models)
        add_dependencies(split neural_models)
        add_custom_command(TARGET split POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:neural_models>"
                "$<TARGET_FILE_DIR:split>"
            COMMENT "Staging neural_models.dll beside split.exe"
            VERBATIM
        )
        add_custom_target(stage_neural_models_split ALL
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:neural_models>"
                "$<TARGET_FILE_DIR:split>"
            DEPENDS neural_models split
            COMMENT "Ensuring neural_models.dll is up to date beside split.exe"
            VERBATIM
        )
    endif()
else()
    if(TARGET neural_models_asset AND DEFINED NEURAL_MODELS_FFNV_FILE)
        add_dependencies(split neural_models_asset)
        add_custom_command(TARGET split POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${NEURAL_MODELS_FFNV_FILE}"
                "$<TARGET_FILE_DIR:split>/neural_models.ffnv"
            COMMENT "Staging neural_models.ffnv beside split"
            VERBATIM
        )
        add_custom_target(stage_neural_models_split ALL
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${NEURAL_MODELS_FFNV_FILE}"
                "$<TARGET_FILE_DIR:split>/neural_models.ffnv"
            DEPENDS neural_models_asset split
            COMMENT "Ensuring neural_models.ffnv is up to date beside split"
            VERBATIM
        )
    endif()
endif()
