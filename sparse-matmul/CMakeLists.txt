cmake_minimum_required(VERSION 4.3)
project(
    sparse_matmul
    VERSION 3.0.0
    DESCRIPTION "Abusing Vector Search for multiplying matrices without visiting most rows"
    HOMEPAGE_URL "https://github.com/ashvardanian/AbusingVectorSearch"
    LANGUAGES C CXX
)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

include(FetchContent)
FetchContent_Declare(
    usearch
    GIT_REPOSITORY https://github.com/unum-cloud/USearch
    GIT_TAG 1f1b957281b13b7859bf2ea44f55a82ef25f9586
    GIT_SUBMODULES "" # USearch fetches its siblings at the commits it pins
    SYSTEM
)
FetchContent_Declare(
    cxxopts
    GIT_REPOSITORY https://github.com/jarro2783/cxxopts
    GIT_TAG 44380e5a44706ab7347f400698c703eb2a196202 # 3.3.1
    SYSTEM
)
FetchContent_MakeAvailable(usearch cxxopts)

add_executable(matmul matmul.cpp)
set_target_properties(matmul PROPERTIES COMPILE_WARNING_AS_ERROR ON)
target_compile_options(matmul PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wold-style-cast -Wconversion -Wsign-conversion)
target_link_libraries(
    matmul PRIVATE usearch_engine_ forkunion::cpp numkong::cpp smashtable::header cxxopts::cxxopts
)
target_compile_features(matmul PRIVATE cxx_std_23)
