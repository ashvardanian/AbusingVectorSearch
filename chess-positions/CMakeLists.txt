cmake_minimum_required(VERSION 4.3)
project(
    chess_positions
    VERSION 3.0.0
    DESCRIPTION "Abusing Vector Search for falling for the same chess trap twice"
    HOMEPAGE_URL "https://github.com/ashvardanian/AbusingVectorSearch"
    LANGUAGES C CXX
)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

set(NUMKONG_FAMILIES "reduce" CACHE STRING "The only kernel families compiled into NumKong")
set(NUMKONG_DTYPES "f64" CACHE STRING "The only types compiled into NumKong")
set(STRINGZILLA_FAMILIES "compare;find" CACHE STRING "The only kernel families compiled into StringZilla")

include(FetchContent)
FetchContent_Declare(
    usearch SYSTEM
    GIT_REPOSITORY https://github.com/unum-cloud/USearch
    GIT_TAG 1f1b957281b13b7859bf2ea44f55a82ef25f9586
    GIT_SUBMODULES "" # USearch fetches its siblings at the commits it pins
)
FetchContent_Declare(
    cxxopts SYSTEM
    GIT_REPOSITORY https://github.com/jarro2783/cxxopts
    GIT_TAG 44380e5a44706ab7347f400698c703eb2a196202 # 3.3.1
)
FetchContent_MakeAvailable(usearch cxxopts)

add_executable(chess chess.cpp)
set_target_properties(chess PROPERTIES COMPILE_WARNING_AS_ERROR ON)
target_compile_options(chess PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wold-style-cast)
target_link_libraries(
    chess PRIVATE usearch_engine_ forkunion::cpp numkong::cpp stringzilla::cpp smashtable::header cxxopts::cxxopts
)
target_compile_features(chess PRIVATE cxx_std_23)
