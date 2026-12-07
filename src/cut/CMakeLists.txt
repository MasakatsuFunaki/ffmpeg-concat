add_executable(cut cut.cpp)
target_link_libraries(cut PRIVATE av_remux av_transcode av_frame neural_vision)
target_compile_definitions(cut PRIVATE ${PLATFORM_DEFS})
ffmpeg_tools_set_warnings(cut)

if(WIN32)
    if(TARGET neural_models)
        add_dependencies(cut neural_models)
        add_custom_command(TARGET cut POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:neural_models>"
                "$<TARGET_FILE_DIR:cut>"
            COMMENT "Staging neural_models.dll beside cut.exe"
            VERBATIM
        )
        add_custom_target(stage_neural_models_cut ALL
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:neural_models>"
                "$<TARGET_FILE_DIR:cut>"
            DEPENDS neural_models cut
            COMMENT "Ensuring neural_models.dll is up to date beside cut.exe"
            VERBATIM
        )
    endif()
else()
    if(TARGET neural_models_asset AND DEFINED NEURAL_MODELS_FFNV_FILE)
        add_dependencies(cut neural_models_asset)
        add_custom_command(TARGET cut POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${NEURAL_MODELS_FFNV_FILE}"
                "$<TARGET_FILE_DIR:cut>/neural_models.ffnv"
            COMMENT "Staging neural_models.ffnv beside cut"
            VERBATIM
        )
        add_custom_target(stage_neural_models_cut ALL
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${NEURAL_MODELS_FFNV_FILE}"
                "$<TARGET_FILE_DIR:cut>/neural_models.ffnv"
            DEPENDS neural_models_asset cut
            COMMENT "Ensuring neural_models.ffnv is up to date beside cut"
            VERBATIM
        )
    endif()
endif()
