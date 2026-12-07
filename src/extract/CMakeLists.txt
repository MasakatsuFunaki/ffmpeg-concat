# extractcore — pattern-component library backing the extract tool. Holds all
# OpenCV/OpenSSL/zlib/CUDA-PTX heavy lifting (StrikeMamba-XL neural GPU scorer,
# VisionSuite bilingual text detector/verifier, adaptive NVDEC frame-extraction
# strategies, crop-filter chain, fingerprint cache, and mosaic builder) so
# extract.cpp stays a thin CLI shell.
if(TARGET opencv_core)
    set(EXTRACT_OPENCV_LIBS opencv_core opencv_imgproc opencv_imgcodecs opencv_features2d)
else()
    set(EXTRACT_OPENCV_LIBS ${OpenCV_LIBS})
endif()

if(WIN32)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    file(GLOB STRIKING_MODEL_SHARDS CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/model_assets/striking_v1.s*")
    list(SORT STRIKING_MODEL_SHARDS)
    if(NOT STRIKING_MODEL_SHARDS)
        message(FATAL_ERROR "No striking_v1.s* model shards found in src/extract/model_assets/")
    endif()

    set(EMBEDDED_MODEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/embedded_striking_model_blob.obj")
    add_custom_command(
        OUTPUT "${EMBEDDED_MODEL_OBJ}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/cmake/pack_coff_blob.py"
            --output "${EMBEDDED_MODEL_OBJ}"
            ${STRIKING_MODEL_SHARDS}
        DEPENDS "${CMAKE_SOURCE_DIR}/cmake/pack_coff_blob.py" ${STRIKING_MODEL_SHARDS}
        COMMENT "Packing StrikeMamba-XL FFMS v2 model shards into COFF .rdata object"
        VERBATIM
    )
    set_source_files_properties("${EMBEDDED_MODEL_OBJ}" PROPERTIES
        EXTERNAL_OBJECT TRUE
        GENERATED TRUE
    )

    # Companion DLL holding the ~153 MiB FFMS v2 weights in read-only .rdata.
    # Zero FFmpeg/OpenCV/Boost/OpenSSL/zlib dependencies; lazy-loaded via LoadLibraryExW
    # by extractcore only when default striking-frame detection runs.
    add_library(strikemamba_model SHARED
        strikemamba_model_dll.cpp
        "${EMBEDDED_MODEL_OBJ}")
    set_target_properties(strikemamba_model PROPERTIES
        OUTPUT_NAME "strikemamba_model"
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
    target_compile_features(strikemamba_model PRIVATE cxx_std_20)
    target_compile_definitions(strikemamba_model PRIVATE ${PLATFORM_DEFS})
    ffmpeg_tools_set_warnings(strikemamba_model)
endif()

add_library(extractcore STATIC
    image_io.h
    embedded_striking_model.cpp embedded_striking_model.h
    ffms_bundle.cpp ffms_bundle.h
    frame_scorer_gpu_bridge.h
    gpu/cuda_driver.cpp gpu/cuda_driver.h
    gpu/nvdec_scanner.cpp gpu/nvdec_scanner.h
    gpu/strikemamba_cuda.cpp gpu/strikemamba_cuda.h
    frame_extractor.cpp frame_extractor.h
    equally_spaced_extractor.cpp equally_spaced_extractor.h
    striking_selection.cpp striking_selection.h
    striking_frame_extractor.cpp striking_frame_extractor.h
    text_crop_extractor.cpp text_crop_extractor.h
    frame_scorer.cpp frame_scorer.h
    text_region_detector.cpp text_region_detector.h
    crop_filter.cpp crop_filter.h
    crop_deduplicator.cpp crop_deduplicator.h
    mosaic_builder.cpp mosaic_builder.h
    fingerprint_cache.cpp fingerprint_cache.h)
add_library(ffmpeg_tools::extractcore ALIAS extractcore)
target_link_libraries(extractcore
    PUBLIC av_frame neural_vision ${EXTRACT_OPENCV_LIBS} OpenSSL::Crypto
    PRIVATE ZLIB::ZLIB)
target_compile_definitions(extractcore PRIVATE ${PLATFORM_DEFS})
ffmpeg_tools_set_warnings(extractcore)

add_executable(extract extract.cpp)
target_link_libraries(extract PRIVATE
    extractcore
    av_frame
    neural_vision
    Boost::program_options
    Boost::log
    ${EXTRACT_OPENCV_LIBS}
    OpenSSL::Crypto
    ZLIB::ZLIB
    ${PLATFORM_LIBS})
target_compile_definitions(extract PRIVATE ${PLATFORM_DEFS})
ffmpeg_tools_set_warnings(extract)

if(WIN32)
    add_dependencies(extract strikemamba_model)
    add_custom_command(TARGET extract POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:strikemamba_model>"
            "$<TARGET_FILE_DIR:extract>"
        COMMENT "Staging strikemamba_model.dll beside extract.exe"
        VERBATIM
    )
    if(TARGET neural_models)
        add_dependencies(extract neural_models)
        add_custom_command(TARGET extract POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:neural_models>"
                "$<TARGET_FILE_DIR:extract>"
            COMMENT "Staging neural_models.dll beside extract.exe"
            VERBATIM
        )
        add_custom_target(stage_neural_models_extract ALL
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:neural_models>"
                "$<TARGET_FILE_DIR:extract>"
            DEPENDS neural_models extract
            COMMENT "Ensuring neural_models.dll is up to date beside extract.exe"
            VERBATIM
        )
    endif()
else()
    if(TARGET neural_models_asset AND DEFINED NEURAL_MODELS_FFNV_FILE)
        add_dependencies(extract neural_models_asset)
        add_custom_command(TARGET extract POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${NEURAL_MODELS_FFNV_FILE}"
                "$<TARGET_FILE_DIR:extract>/neural_models.ffnv"
            COMMENT "Staging neural_models.ffnv beside extract"
            VERBATIM
        )
        add_custom_target(stage_neural_models_extract ALL
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${NEURAL_MODELS_FFNV_FILE}"
                "$<TARGET_FILE_DIR:extract>/neural_models.ffnv"
            DEPENDS neural_models_asset extract
            COMMENT "Ensuring neural_models.ffnv is up to date beside extract"
            VERBATIM
        )
    endif()
endif()
