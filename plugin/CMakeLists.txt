cmake_minimum_required(VERSION 3.22)
if(APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS deployment version")
endif()
project(SerumFinder VERSION 1.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG 8.0.6
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(JUCE)

set(SERUM_FINDER_SOURCES
    Source/BackendClient.cpp
    Source/BackendClient.h
    Source/PluginProcessor.cpp
    Source/PluginProcessor.h
    Source/ReferenceCapture.cpp
    Source/ReferenceCapture.h
    Source/CaptureGain.h
    Source/PluginEditor.cpp
    Source/PluginEditor.h
    Source/ResultTrash.cpp
    Source/ResultTrash.h
    Source/SFTheme.h
    Source/SFLogo.h
)

# Logo assets shared by the plugin and the installer (see plugin/Resources/make_icons.py).
# Font notices are shipped in the payload (see Resources/fonts/*OFL.txt).
set(SERUM_FINDER_ICON "${CMAKE_CURRENT_SOURCE_DIR}/Resources/app-icon.png")
juce_add_binary_data(SerumFinderAssets
    HEADER_NAME SFBinaryData.h
    NAMESPACE SFBinaryData
    SOURCES
        Resources/logo-mark.svg
        Resources/app-icon.png
        Resources/fonts/Unbounded-Medium.ttf
        Resources/fonts/Unbounded-ExtraBold.ttf
        Resources/fonts/Lilex-Regular.ttf
        Resources/fonts/Lilex-Bold.ttf
)
set_target_properties(SerumFinderAssets PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(APPLE)
    set(SF_PLUGIN_FORMATS AU VST3 Standalone)
else()
    set(SF_PLUGIN_FORMATS VST3 Standalone)
endif()

# 1. Search instrument (retain the internal manufacturer and plugin codes)
juce_add_plugin(SerumFinder
    COMPANY_NAME "Lil Grass Block"
    BUNDLE_ID "com.serumfinder.plugin"
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    PLUGIN_MANUFACTURER_CODE Srfm
    PLUGIN_CODE Srf1
    VST3_CATEGORIES Instrument Synth Tools
    FORMATS ${SF_PLUGIN_FORMATS}
    PRODUCT_NAME "Sound Detox"
    ICON_BIG "${SERUM_FINDER_ICON}"     # also becomes Plugin.ico + desktop.ini in the .vst3 bundle / .icns on macOS
    ICON_SMALL "${SERUM_FINDER_ICON}"
)

juce_generate_juce_header(SerumFinder)
target_sources(SerumFinder PRIVATE ${SERUM_FINDER_SOURCES})
target_compile_options(SerumFinder PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
target_compile_definitions(SerumFinder PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_STRICT_REFCOUNTEDPOINTER=1
)
target_link_libraries(SerumFinder
    PRIVATE
        SerumFinderAssets
        juce::juce_audio_utils
        juce::juce_audio_formats
        juce::juce_gui_extra
        "$<$<PLATFORM_ID:Windows>:shell32;ole32;uuid>"
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# 2. Sound Detox Setup (preserve the existing installer artifact names and bundle ID)
juce_add_gui_app(SoundDetoxSetup
    COMPANY_NAME "lil grass block"
    BUNDLE_ID "com.serumfinder.setup"
    PRODUCT_NAME "SoundDetoxSetup"
    PLIST_TO_MERGE "<plist><dict><key>CFBundleDisplayName</key><string>Sound Detox Setup</string></dict></plist>"
    ICON_BIG "${SERUM_FINDER_ICON}"     # exe / app bundle icon
    ICON_SMALL "${SERUM_FINDER_ICON}"
)

juce_generate_juce_header(SoundDetoxSetup)
target_sources(SoundDetoxSetup PRIVATE Installer/Main.cpp)
target_compile_options(SoundDetoxSetup PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
target_compile_definitions(SoundDetoxSetup PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_STRICT_REFCOUNTEDPOINTER=1
)
target_link_libraries(SoundDetoxSetup
    PRIVATE
        SerumFinderAssets
        juce::juce_gui_extra
        juce::juce_core
        juce::juce_data_structures
        $<$<PLATFORM_ID:Windows>:shell32 rstrtmgr>
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

if(WIN32)
    add_executable(SoundDetoxCaptureGainTest EXCLUDE_FROM_ALL ../tests/windows_capture_gain.cpp)

    # The CLAP descriptor is independent of the legacy VST3 instrument classification.
    FetchContent_Declare(
        clap_juce_extensions
        GIT_REPOSITORY https://github.com/free-audio/clap-juce-extensions.git
        GIT_TAG 1a1f724153f7fe9960804b045d8d708f3eb29ac3
    )
    FetchContent_MakeAvailable(clap_juce_extensions)
    target_compile_definitions(SerumFinder PRIVATE SF_HAS_CLAP=1)
    clap_juce_extensions_plugin(TARGET SerumFinder
        CLAP_ID "com.lilgrassblock.sounddetox"
        CLAP_FEATURES audio-effect
    )
    set_target_properties(SerumFinder_Standalone PROPERTIES OUTPUT_NAME "SoundDetox")

    set(SF_LOCAL_VENV_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/Scripts/python.exe")
    if(EXISTS "${SF_LOCAL_VENV_PYTHON}")
        set(SF_PYTHON_EXECUTABLE "${SF_LOCAL_VENV_PYTHON}")
    else()
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        set(SF_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
    endif()

    set(SF_PAYLOAD_ZIP "${CMAKE_CURRENT_BINARY_DIR}/payload.zip")
    set(SF_PAYLOAD_RC "${CMAKE_CURRENT_BINARY_DIR}/payload.rc")
    if(NOT EXISTS "${SF_PAYLOAD_ZIP}")
        file(WRITE "${SF_PAYLOAD_ZIP}" "")
    endif()
    if(NOT EXISTS "${SF_PAYLOAD_RC}")
        file(TO_CMAKE_PATH "${SF_PAYLOAD_ZIP}" SF_PAYLOAD_ZIP_FWD)
        file(WRITE "${SF_PAYLOAD_RC}"
            "#undef WIN32_LEAN_AND_MEAN\n"
            "#define WIN32_LEAN_AND_MEAN\n"
            "#include <windows.h>\n"
            "101 RCDATA \"${SF_PAYLOAD_ZIP_FWD}\"\n"
        )
    endif()

    option(SF_BUNDLE_LOCAL_FXP "Build and bundle the FXP converter for local Windows use" OFF)
    if(SF_BUNDLE_LOCAL_FXP)
        if("$ENV{GITHUB_ACTIONS}" STREQUAL "true")
            message(FATAL_ERROR "The converter bundle is not cleared for redistribution")
        endif()
        add_custom_target(SerumFinderLocalFxp
            COMMAND "${SF_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build_fxp_converter.py"
                "${CMAKE_CURRENT_BINARY_DIR}"
            COMMENT "Building the pinned Serum FXP converter for local use"
            VERBATIM)
        set(SF_LOCAL_FXP_ARGS --local-fxp-build-dir "${CMAKE_CURRENT_BINARY_DIR}")
        set(SF_LOCAL_FXP_TARGET SerumFinderLocalFxp)
    endif()

    file(GLOB SF_PY_SRC_INPUTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../src/*.py")
    add_custom_target(SerumFinderPayload
        COMMAND "${SF_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Installer/pack_payload.py"
            --repo-root "${CMAKE_CURRENT_SOURCE_DIR}/.."
            --vst3-dir "$<TARGET_FILE_DIR:SerumFinder_VST3>/../.."
            --clap-file "$<TARGET_FILE:SerumFinder_CLAP>"
            --clap-source-dir "${clap_juce_extensions_SOURCE_DIR}"
            --standalone-file "$<TARGET_FILE:SerumFinder_Standalone>"
            --out-zip "${SF_PAYLOAD_ZIP}"
            --out-rc "${SF_PAYLOAD_RC}"
            --version "${PROJECT_VERSION}"
            ${SF_LOCAL_FXP_ARGS}
        DEPENDS
            SerumFinder_VST3
            SerumFinder_CLAP
            SerumFinder_Standalone
            ${SF_LOCAL_FXP_TARGET}
            "${CMAKE_CURRENT_SOURCE_DIR}/Installer/pack_payload.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../models/timbre_encoder_v3.onnx"
            "${CMAKE_CURRENT_SOURCE_DIR}/../models/basic_pitch_nmp.onnx"
            "${CMAKE_CURRENT_SOURCE_DIR}/../config.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../server.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../index_library.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../requirements.txt"
            ${SF_PY_SRC_INPUTS}
        BYPRODUCTS "${SF_PAYLOAD_ZIP}" "${SF_PAYLOAD_RC}"
        COMMENT "Packing standalone payload.zip for SoundDetoxSetup.exe"
        VERBATIM
    )

    target_include_directories(SoundDetoxSetup PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(SoundDetoxSetup PRIVATE "JUCE_USER_DEFINED_RC_FILE=<payload.rc>")
    if(TARGET SoundDetoxSetup_rc_lib)
        add_dependencies(SoundDetoxSetup_rc_lib SerumFinderPayload)
    endif()
    add_dependencies(SoundDetoxSetup SerumFinderPayload)
    set_source_files_properties(
        "${CMAKE_CURRENT_BINARY_DIR}/SoundDetoxSetup_artefacts/JuceLibraryCode/SoundDetoxSetup_resources.rc"
        PROPERTIES OBJECT_DEPENDS "${SF_PAYLOAD_ZIP};${SF_PAYLOAD_RC}"
    )

    option(SF_COPY_SETUP_TO_ROOT "Copy the Windows installer to the repository root" ON)
    if(SF_COPY_SETUP_TO_ROOT)
        add_custom_command(TARGET SoundDetoxSetup POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:SoundDetoxSetup>
                "${CMAKE_CURRENT_SOURCE_DIR}/../SoundDetoxSetup.exe"
            COMMENT "Copying SoundDetoxSetup.exe to project root"
        )
    endif()

    # The Windows developer installer can fall back to the repo-root VST3.
    option(SF_COPY_VST3_TO_ROOT "Copy the Windows VST3 bundle to the repository root" ON)
    if(SF_COPY_VST3_TO_ROOT)
        add_custom_command(TARGET SerumFinder_VST3 POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                "$<TARGET_FILE_DIR:SerumFinder_VST3>/../.."
                "${CMAKE_CURRENT_SOURCE_DIR}/../Sound Detox.vst3"
            COMMENT "Copying Sound Detox.vst3 to project root"
        )
    endif()
elseif(APPLE)
    set(SF_LOCAL_VENV_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/bin/python3")
    if(EXISTS "${SF_LOCAL_VENV_PYTHON}")
        set(SF_PYTHON_EXECUTABLE "${SF_LOCAL_VENV_PYTHON}")
    else()
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        set(SF_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
    endif()

    set(SF_PAYLOAD_ZIP "${CMAKE_CURRENT_BINARY_DIR}/payload.zip")
    file(GLOB SF_PY_SRC_INPUTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../src/*.py")
    add_custom_target(SerumFinderPayload
        COMMAND "${SF_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Installer/pack_payload.py"
            --repo-root "${CMAKE_CURRENT_SOURCE_DIR}/.."
            --vst3-dir "$<TARGET_BUNDLE_DIR:SerumFinder_VST3>"
            --au-dir "$<TARGET_BUNDLE_DIR:SerumFinder_AU>"
            --out-zip "${SF_PAYLOAD_ZIP}"
        DEPENDS
            SerumFinder_VST3
            SerumFinder_AU
            "${CMAKE_CURRENT_SOURCE_DIR}/Installer/pack_payload.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../models/timbre_encoder_v3.onnx"
            "${CMAKE_CURRENT_SOURCE_DIR}/../models/basic_pitch_nmp.onnx"
            "${CMAKE_CURRENT_SOURCE_DIR}/../config.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../server.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../index_library.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../requirements.txt"
            ${SF_PY_SRC_INPUTS}
        BYPRODUCTS "${SF_PAYLOAD_ZIP}"
        COMMENT "Packing standalone payload.zip for SoundDetoxSetup.app"
        VERBATIM
    )

    add_dependencies(SoundDetoxSetup SerumFinderPayload)
    add_custom_command(TARGET SoundDetoxSetup POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "$<TARGET_BUNDLE_CONTENT_DIR:SoundDetoxSetup>/Resources"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${SF_PAYLOAD_ZIP}"
            "$<TARGET_BUNDLE_CONTENT_DIR:SoundDetoxSetup>/Resources/payload.zip"
        COMMENT "Embedding payload.zip into SoundDetoxSetup.app/Contents/Resources"
    )
endif()
