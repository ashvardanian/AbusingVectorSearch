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

# The only parts of the libraries to compile, as we call no others
set(USEARCH_DENSE_DTYPES i8)
set(NUMKONG_FAMILIES dot dots reduce)
set(NUMKONG_DTYPES i8 i32)

include(FetchContent)
FetchContent_Declare(
    usearch SYSTEM
    GIT_REPOSITORY https://github.com/unum-cloud/USearch
    GIT_TAG 1f1b957281b13b7859bf2ea44f55a82ef25f9586
    GIT_SUBMODULES "" # USearch fetches its siblings at the commits it pins
)
FetchContent_MakeAvailable(usearch)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavfilter libavformat libavcodec libavutil)

# Only our own program, as the libraries above keep their own flags. It uses GNU extensions, so without -Wpedantic.
set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
add_compile_options(-Wall -Wextra -Wshadow -Wconversion -Wsign-conversion)

add_executable(clips clips.c23)
set_source_files_properties(clips.c23 PROPERTIES LANGUAGE C)
target_compile_features(clips PRIVATE c_std_23)
target_link_libraries(clips PRIVATE usearch::static numkong::static forkunion::static PkgConfig::FFMPEG)
