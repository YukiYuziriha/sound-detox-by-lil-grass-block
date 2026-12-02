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
)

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
    FORMATS VST3
    PRODUCT_NAME "Serum Finder"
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
        juce::juce_audio_utils
        juce::juce_audio_formats
        juce::juce_gui_extra
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# 2. Effect VST3 (loads on Mixer / Master for live Track Capture + pass-through)
juce_add_plugin(SerumFinderFX
    COMPANY_NAME "SerumFinder"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    PLUGIN_MANUFACTURER_CODE Srfm
    PLUGIN_CODE Srf2
    VST3_CATEGORIES Fx Tools
    FORMATS VST3
    PRODUCT_NAME "Serum Finder FX"
)

juce_generate_juce_header(SerumFinderFX)
target_sources(SerumFinderFX PRIVATE ${SERUM_FINDER_SOURCES})
target_compile_options(SerumFinderFX PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
target_compile_definitions(SerumFinderFX PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_STRICT_REFCOUNTEDPOINTER=1
)
target_link_libraries(SerumFinderFX
    PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_formats
        juce::juce_gui_extra
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# 3. Minimalist Native Windows GUI Installer (SerumFinderSetup.exe)
juce_add_gui_app(SerumFinderSetup
    COMPANY_NAME "SerumFinder"
    PRODUCT_NAME "SerumFinderSetup"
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
        juce::juce_gui_extra
        juce::juce_core
        juce::juce_data_structures
        $<$<PLATFORM_ID:Windows>:shell32>
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

add_custom_command(TARGET SerumFinderSetup POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:SerumFinderSetup>
        "${CMAKE_CURRENT_SOURCE_DIR}/../SerumFinderSetup.exe"
    COMMENT "Copying SerumFinderSetup.exe to project root"
)
