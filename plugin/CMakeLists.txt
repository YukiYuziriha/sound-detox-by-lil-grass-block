cmake_minimum_required(VERSION 3.22)
project(SerumFinder VERSION 1.0.0 LANGUAGES CXX)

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
    Source/PluginEditor.cpp
    Source/PluginEditor.h
    Source/SFTheme.h
    Source/SFLogo.h
)

# Logo assets shared by the plugin and the installer (see plugin/Resources/make_icons.py).
# Unbounded is OFL-licensed: plugin/Resources/fonts/OFL.txt
set(SERUM_FINDER_ICON "${CMAKE_CURRENT_SOURCE_DIR}/Resources/app-icon.png")
juce_add_binary_data(SerumFinderAssets
    HEADER_NAME SFBinaryData.h
    NAMESPACE SFBinaryData
    SOURCES
        Resources/logo-mark.svg
        Resources/app-icon.png
        Resources/fonts/Unbounded-Medium.ttf
        Resources/fonts/Unbounded-ExtraBold.ttf
)
set_target_properties(SerumFinderAssets PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 1. Synth / Instrument VST3 (loads in FL Studio Channel Rack alongside Serum / Serum 2)
juce_add_plugin(SerumFinder
    COMPANY_NAME "SerumFinder"
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    PLUGIN_MANUFACTURER_CODE Srfm
    PLUGIN_CODE Srf1
    VST3_CATEGORIES Instrument Synth Tools
    FORMATS VST3 Standalone  # Standalone is for UI checks only; the installer ships the VST3
    PRODUCT_NAME "Serum Finder"
    ICON_BIG "${SERUM_FINDER_ICON}"     # also becomes Plugin.ico + desktop.ini in the .vst3 bundle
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
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# 2. Minimalist Native Windows GUI Installer (SerumFinderSetup.exe)
juce_add_gui_app(SerumFinderSetup
    COMPANY_NAME "SerumFinder"
    PRODUCT_NAME "SerumFinderSetup"
    ICON_BIG "${SERUM_FINDER_ICON}"     # exe icon (Explorer, taskbar, title bar)
    ICON_SMALL "${SERUM_FINDER_ICON}"
)

juce_generate_juce_header(SerumFinderSetup)
target_sources(SerumFinderSetup PRIVATE Installer/Main.cpp)
target_compile_options(SerumFinderSetup PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
target_compile_definitions(SerumFinderSetup PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_STRICT_REFCOUNTEDPOINTER=1
)
target_link_libraries(SerumFinderSetup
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

    file(GLOB SF_PY_SRC_INPUTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../src/*.py")
    add_custom_target(SerumFinderPayload
        COMMAND "${SF_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Installer/pack_payload.py"
            --repo-root "${CMAKE_CURRENT_SOURCE_DIR}/.."
            --vst3-dir "$<TARGET_FILE_DIR:SerumFinder_VST3>/../.."
            --out-zip "${SF_PAYLOAD_ZIP}"
            --out-rc "${SF_PAYLOAD_RC}"
        DEPENDS
            SerumFinder_VST3
            "${CMAKE_CURRENT_SOURCE_DIR}/Installer/pack_payload.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../models/timbre_encoder_v1.onnx"
            "${CMAKE_CURRENT_SOURCE_DIR}/../config.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../server.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../index_library.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/../requirements.txt"
            ${SF_PY_SRC_INPUTS}
        BYPRODUCTS "${SF_PAYLOAD_ZIP}" "${SF_PAYLOAD_RC}"
        COMMENT "Packing standalone payload.zip for SerumFinderSetup.exe"
        VERBATIM
    )

    target_include_directories(SerumFinderSetup PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(SerumFinderSetup PRIVATE "JUCE_USER_DEFINED_RC_FILE=<payload.rc>")
    if(TARGET SerumFinderSetup_rc_lib)
        add_dependencies(SerumFinderSetup_rc_lib SerumFinderPayload)
    endif()
    add_dependencies(SerumFinderSetup SerumFinderPayload)
    set_source_files_properties(
        "${CMAKE_CURRENT_BINARY_DIR}/SerumFinderSetup_artefacts/JuceLibraryCode/SerumFinderSetup_resources.rc"
        PROPERTIES OBJECT_DEPENDS "${SF_PAYLOAD_ZIP};${SF_PAYLOAD_RC}"
    )
endif()

add_custom_command(TARGET SerumFinderSetup POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:SerumFinderSetup>
        "${CMAKE_CURRENT_SOURCE_DIR}/../SerumFinderSetup.exe"
    COMMENT "Copying SerumFinderSetup.exe to project root"
)

# The installer falls back to "Serum Finder.vst3" next to itself when plugin/build is absent
# (fresh clone), so keep a copy of the built bundle in the project root as well.
add_custom_command(TARGET SerumFinder_VST3 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "$<TARGET_FILE_DIR:SerumFinder_VST3>/../.."
        "${CMAKE_CURRENT_SOURCE_DIR}/../Serum Finder.vst3"
    COMMENT "Copying Serum Finder.vst3 to project root"
)
