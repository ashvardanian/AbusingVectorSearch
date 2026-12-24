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

# The only parts of the libraries to compile, as we call no others
set(USEARCH_DENSE_DTYPES f16 bf16)
set(NUMKONG_FAMILIES sparse)
set(NUMKONG_DTYPES bf16 u16)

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

# Only our own programs, as the libraries above keep their own flags
add_compile_definitions(NOMINMAX) # or <windows.h> replaces `std::min` and `std::max`
if (NOT MSVC)
    set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:C,CXX>:-Wall;-Wextra;-Wpedantic;-Wshadow;-Wconversion;-Wsign-conversion>"
        "$<$<COMPILE_LANGUAGE:CXX>:-Wold-style-cast>"
    )
endif ()

add_executable(matmul matmul.cpp)
target_link_libraries(
    matmul PRIVATE usearch_engine_ forkunion::cpp numkong::cpp smashtable::header cxxopts::cxxopts
)

# The program in C99 keeps the larger matrix on an SSD
add_executable(matmul_c99 matmul.c99)
set_source_files_properties(matmul.c99 PROPERTIES LANGUAGE C)
set_target_properties(matmul_c99 PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_link_libraries(matmul_c99 PRIVATE usearch::static forkunion::static)

# The same program in Fortran, on OpenMP threads
include(CheckLanguage)
check_language(Fortran)
if (CMAKE_Fortran_COMPILER)
    enable_language(Fortran)
    find_package(OpenMP COMPONENTS Fortran)
endif ()
if (OpenMP_Fortran_FOUND)
    add_executable(matmul_fortran usearch.f90 matmul.f90)
    target_compile_options(matmul_fortran PRIVATE -std=f2018 -Wall -Wextra)
    target_link_libraries(matmul_fortran PRIVATE usearch::static OpenMP::OpenMP_Fortran)
else ()
    message(STATUS "Skipping matmul_fortran, as there is no Fortran compiler with OpenMP")
endif ()
