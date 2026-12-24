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
set(USEARCH_MARCH v128)
set(USEARCH_MULTIVERSIONED OFF)

# The only parts of the libraries to compile, as we call no others
set(USEARCH_DENSE_DTYPES "")
set(USEARCH_SEQUENCE_METRICS utf8-containment)
set(STRINGZILLA_FAMILIES compare find substrings utf8_runes)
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

# Only our own program, as the libraries above keep their own flags
set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast)

add_executable(quotes quotes.cpp)
target_link_libraries(quotes PRIVATE usearch::cpp stringzilla::cpp smashtable::header)
target_link_options(quotes PRIVATE -lembind -sALLOW_MEMORY_GROWTH)
set_target_properties(quotes PROPERTIES SUFFIX .mjs) # makes Emscripten write a module to import

# The build folder is the whole page, and links show edits and later downloads without a rebuild
foreach (file_ IN ITEMS index.html quotes.js posts.csv)
    file(CREATE_LINK ${CMAKE_CURRENT_SOURCE_DIR}/${file_} ${CMAKE_CURRENT_BINARY_DIR}/${file_} SYMBOLIC)
endforeach ()
