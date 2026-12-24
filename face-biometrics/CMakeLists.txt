cmake_minimum_required(VERSION 4.3)
project(
    face_biometrics
    VERSION 3.0.0
    DESCRIPTION "Abusing Vector Search for never forgetting a face"
    HOMEPAGE_URL "https://github.com/ashvardanian/AbusingVectorSearch"
    LANGUAGES C CXX
)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(USEARCH_DENSE_DTYPES "f16" CACHE STRING "The only storage type compiled into USearch")
set(NUMKONG_FAMILIES "dot;spatial" CACHE STRING "The only kernel families compiled into NumKong")
set(NUMKONG_DTYPES "f32" CACHE STRING "The only types compiled into NumKong")
set(STRINGZILLA_FAMILIES "compare;find" CACHE STRING "The only kernel families compiled into StringZilla")

# USearch fetches the libraries it builds on, ForkUnion among them, so its submodules would repeat the download.
include(FetchContent)
FetchContent_Declare(
    usearch
    GIT_REPOSITORY https://github.com/unum-cloud/USearch
    GIT_TAG 1f1b957281b13b7859bf2ea44f55a82ef25f9586
    GIT_SUBMODULES ""
    SYSTEM
)
FetchContent_Declare(
    cxxopts
    GIT_REPOSITORY https://github.com/jarro2783/cxxopts
    GIT_TAG 44380e5a44706ab7347f400698c703eb2a196202 # 3.3.1
    SYSTEM
)
FetchContent_MakeAvailable(usearch cxxopts)
find_package(OpenCV REQUIRED COMPONENTS core dnn imgcodecs objdetect)
find_package(ONNX CONFIG REQUIRED)

# The CMake package in Microsoft's archives names a folder that isn't there, so look for the files instead.
find_path(ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime REQUIRED)

add_executable(faces faces.cpp)
set_target_properties(faces PROPERTIES COMPILE_WARNING_AS_ERROR ON)
# USearch fills the output fields of its arguments itself, so ours stay out of the initializers.
target_compile_options(
    faces PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wold-style-cast -Wno-missing-field-initializers
)
target_include_directories(faces SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE})
target_link_libraries(
    faces PRIVATE usearch::cpp forkunion::cpp numkong::cpp smashtable::header stringzilla::cpp cxxopts::cxxopts
                  ${ONNXRUNTIME_LIBRARY} ONNX::onnx_proto ${OpenCV_LIBS}
)
