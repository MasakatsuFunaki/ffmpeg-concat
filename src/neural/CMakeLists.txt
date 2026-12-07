# neural_vision — shared in-process CPU/ThreadPool vision & temporal inference
# library (SpatialBoxNet, GlyphEmbedNet, ShotChapterNet over FFNZ/FFNV v1).
if(TARGET opencv_core)
    set(NEURAL_OPENCV_LIBS opencv_core opencv_imgproc)
else()
    set(NEURAL_OPENCV_LIBS ${OpenCV_LIBS})
endif()

add_library(neural_vision STATIC
    vision_suite.h
    vision_suite.cpp
    ffnv_bundle.h
    ffnv_bundle.cpp
    neural_ops.h
    neural_ops.cpp)
add_library(ffmpeg_tools::neural_vision ALIAS neural_vision)
target_link_libraries(neural_vision
    PUBLIC av_frame
    PRIVATE ${NEURAL_OPENCV_LIBS} OpenSSL::Crypto ZLIB::ZLIB)
target_compile_definitions(neural_vision PRIVATE ${PLATFORM_DEFS})
ffmpeg_tools_set_warnings(neural_vision)

file(GLOB NEURAL_MODEL_SHARDS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/model_assets/vision_v1.s*")
list(SORT NEURAL_MODEL_SHARDS)

if(NEURAL_MODEL_SHARDS)
    set(NEURAL_MODEL_INPUT_SHARDS ${NEURAL_MODEL_SHARDS})
    set(NEURAL_HAS_TRAINED_MODEL ON CACHE INTERNAL
        "True when trained vision_v1.s* model shards are present")
else()
    set(NEURAL_HAS_TRAINED_MODEL OFF CACHE INTERNAL
        "True when trained vision_v1.s* model shards are present")
    set(_EMPTY_VISION_FALLBACK "${CMAKE_CURRENT_BINARY_DIR}/empty_vision.bin")
    if(NOT EXISTS "${_EMPTY_VISION_FALLBACK}")
        string(REPEAT "0" 64 _EMPTY_VISION_PAD)
        file(WRITE "${_EMPTY_VISION_FALLBACK}" "${_EMPTY_VISION_PAD}")
    endif()
    set(NEURAL_MODEL_INPUT_SHARDS "${_EMPTY_VISION_FALLBACK}")
endif()

if(WIN32)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(EMBEDDED_NEURAL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/embedded_neural_models_blob.obj")
    add_custom_command(
        OUTPUT "${EMBEDDED_NEURAL_OBJ}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/cmake/pack_coff_blob.py"
            --output "${EMBEDDED_NEURAL_OBJ}"
            ${NEURAL_MODEL_INPUT_SHARDS}
        DEPENDS "${CMAKE_SOURCE_DIR}/cmake/pack_coff_blob.py" ${NEURAL_MODEL_INPUT_SHARDS}
        COMMENT "Packing VisionSuite FFNV v1 model shards into COFF .rdata object"
        VERBATIM
    )
    set_source_files_properties("${EMBEDDED_NEURAL_OBJ}" PROPERTIES
        EXTERNAL_OBJECT TRUE
        GENERATED TRUE
    )

    # Companion DLL holding the FFNV v1 weights in read-only .rdata.
    # Zero FFmpeg/OpenCV/Boost/OpenSSL/zlib dependencies; lazy-loaded via LoadLibraryExW
    # by neural_vision only when VisionSuite::load({}) runs.
    add_library(neural_models SHARED
        neural_models_dll.cpp
        "${EMBEDDED_NEURAL_OBJ}")
    set_target_properties(neural_models PROPERTIES
        OUTPUT_NAME "neural_models"
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
    target_compile_features(neural_models PRIVATE cxx_std_20)
    target_compile_definitions(neural_models PRIVATE ${PLATFORM_DEFS})
    ffmpeg_tools_set_warnings(neural_models)
else()
    set(_NEURAL_MODELS_FFNV_OUT "${CMAKE_CURRENT_BINARY_DIR}/neural_models.ffnv")
    list(LENGTH NEURAL_MODEL_INPUT_SHARDS _NEURAL_SHARD_COUNT)
    if(_NEURAL_SHARD_COUNT EQUAL 1)
        list(GET NEURAL_MODEL_INPUT_SHARDS 0 _NEURAL_PRIMARY_SHARD)
        add_custom_command(
            OUTPUT "${_NEURAL_MODELS_FFNV_OUT}"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${_NEURAL_PRIMARY_SHARD}"
                "${_NEURAL_MODELS_FFNV_OUT}"
            DEPENDS ${_NEURAL_PRIMARY_SHARD}
            COMMENT "Staging VisionSuite neural_models.ffnv bundle"
            VERBATIM
        )
    else()
        add_custom_command(
            OUTPUT "${_NEURAL_MODELS_FFNV_OUT}"
            COMMAND cat ${NEURAL_MODEL_INPUT_SHARDS} > "${_NEURAL_MODELS_FFNV_OUT}"
            DEPENDS ${NEURAL_MODEL_INPUT_SHARDS}
            COMMENT "Concatenating VisionSuite neural_models.ffnv shards"
            VERBATIM
        )
    endif()
    add_custom_target(neural_models_asset ALL DEPENDS "${_NEURAL_MODELS_FFNV_OUT}")
    set(NEURAL_MODELS_FFNV_FILE "${_NEURAL_MODELS_FFNV_OUT}" CACHE INTERNAL
        "Generated neural_models.ffnv bundle path")
endif()
