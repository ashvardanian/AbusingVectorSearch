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

set(USEARCH_DENSE_DTYPES "f16;bf16" CACHE STRING "The only storage types compiled into USearch")
set(NUMKONG_FAMILIES "sparse" CACHE STRING "The only kernel families compiled into NumKong")
set(NUMKONG_DTYPES "bf16;u16" CACHE STRING "The only types compiled into NumKong")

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

# The program in C99 keeps the larger matrix on an SSD, and reads it from OpenMP threads
find_package(OpenMP COMPONENTS C)
if (OpenMP_C_FOUND)
    add_executable(matmul_c99 matmul.c99)
    set_source_files_properties(matmul.c99 PROPERTIES LANGUAGE C)
    set_target_properties(
        matmul_c99 PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF COMPILE_WARNING_AS_ERROR ON
    )
    target_compile_options(matmul_c99 PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)
    target_link_libraries(matmul_c99 PRIVATE usearch::static OpenMP::OpenMP_C)
else ()
    message(STATUS "Skipping matmul_c99, as the C compiler has no OpenMP")
endif ()

# The same program in Fortran
include(CheckLanguage)
check_language(Fortran)
if (CMAKE_Fortran_COMPILER)
    enable_language(Fortran)
    find_package(OpenMP COMPONENTS Fortran)
endif ()
if (OpenMP_Fortran_FOUND)
    add_executable(matmul_fortran usearch.f90 matmul.f90)
    set_target_properties(matmul_fortran PROPERTIES COMPILE_WARNING_AS_ERROR ON)
    target_compile_options(matmul_fortran PRIVATE -std=f2018 -Wall -Wextra)
    target_link_libraries(matmul_fortran PRIVATE usearch::static OpenMP::OpenMP_Fortran)
else ()
    message(STATUS "Skipping matmul_fortran, as there is no Fortran compiler with OpenMP")
endif ()
