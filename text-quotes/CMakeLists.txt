cmake_minimum_required(VERSION 4.3)

# Emscripten calls the processor "x86" by default, and the libraries would then pick the wrong kernels
set(EMSCRIPTEN_SYSTEM_PROCESSOR wasm32)
project(
    text_quotes
    VERSION 3.0.0
    DESCRIPTION "Abusing Vector Search for finding that comment you half remember"
    HOMEPAGE_URL "https://github.com/ashvardanian/AbusingVectorSearch"
    LANGUAGES C CXX
)

if (NOT EMSCRIPTEN)
    message(FATAL_ERROR "The page needs WebAssembly, so configure with `emcmake cmake`")
endif ()
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

# Every current browser runs 128-bit SIMD, and one thread needs no special headers from the server
set(USEARCH_MARCH "v128" CACHE STRING "")
set(USEARCH_MULTIVERSIONED OFF CACHE BOOL "")
set(USEARCH_DENSE_DTYPES "" CACHE STRING "")
set(USEARCH_SEQUENCE_METRICS "utf8-containment" CACHE STRING "")
set(STRINGZILLA_FAMILIES "compare;find;substrings;utf8_runes" CACHE STRING "")
# Texts need no spatial kernels, which fail to compile under Emscripten
add_compile_definitions(NUMKONG_FAMILY_SPATIALS=0)

include(FetchContent)
FetchContent_Declare(
    usearch SYSTEM
    GIT_REPOSITORY https://github.com/unum-cloud/USearch
    GIT_TAG 1f1b957281b13b7859bf2ea44f55a82ef25f9586
    GIT_SUBMODULES "" # USearch fetches its siblings at the commits it pins
)
FetchContent_MakeAvailable(usearch)

add_executable(quotes quotes.cpp)
set_target_properties(quotes PROPERTIES COMPILE_WARNING_AS_ERROR ON)
target_compile_options(quotes PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
target_link_libraries(quotes PRIVATE usearch::cpp stringzilla::cpp smashtable::header)
target_link_options(quotes PRIVATE -lembind -sEXPORT_ES6 -sALLOW_MEMORY_GROWTH)
