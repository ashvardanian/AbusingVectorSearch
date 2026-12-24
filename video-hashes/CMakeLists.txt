cmake_minimum_required(VERSION 4.3)
project(
    video_hashes
    VERSION 3.0.0
    DESCRIPTION "Abusing Vector Search for finding the full video behind that viral clip"
    HOMEPAGE_URL "https://github.com/ashvardanian/AbusingVectorSearch"
    LANGUAGES C CXX # USearch itself is in C++
)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

set(USEARCH_DENSE_DTYPES "i8" CACHE STRING "The only storage type compiled into USearch")
set(NUMKONG_FAMILIES "dot;dots;reduce" CACHE STRING "The only kernel families compiled into NumKong")
set(NUMKONG_DTYPES "i8;i32" CACHE STRING "The only types compiled into NumKong")

# USearch fetches the libraries it builds on, NumKong and ForkUnion among them
include(FetchContent)
FetchContent_Declare(
    usearch SYSTEM
    GIT_REPOSITORY https://github.com/unum-cloud/USearch
    GIT_TAG 1f1b957281b13b7859bf2ea44f55a82ef25f9586
    GIT_SUBMODULES ""
)
FetchContent_MakeAvailable(usearch)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavfilter libavformat libavcodec libavutil)

add_executable(clips clips.c23)
set_source_files_properties(clips.c23 PROPERTIES LANGUAGE C)
set_target_properties(
    clips PROPERTIES C_STANDARD 23 C_STANDARD_REQUIRED ON C_EXTENSIONS ON COMPILE_WARNING_AS_ERROR ON
)
target_compile_options(clips PRIVATE -Wall -Wextra -Wshadow)
target_link_libraries(clips PRIVATE usearch::static numkong::static forkunion::static PkgConfig::FFMPEG)
