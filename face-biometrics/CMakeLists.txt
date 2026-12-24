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

# The only parts of the libraries to compile, as we call no others
set(USEARCH_DENSE_DTYPES f16)
set(NUMKONG_FAMILIES dot spatial)
set(NUMKONG_DTYPES f32)
set(STRINGZILLA_FAMILIES compare find)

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

find_package(OpenCV REQUIRED COMPONENTS core dnn imgcodecs objdetect)
find_package(ONNX CONFIG REQUIRED)

# The CMake package in Microsoft's archives names a folder that isn't there, so look for the files instead.
find_path(ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime REQUIRED)

# Only our own programs, as the libraries above keep their own flags
add_compile_definitions(NOMINMAX) # or <windows.h> replaces `std::min` and `std::max`
if (NOT MSVC)
    set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
    add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast)
    add_compile_options(-Wno-missing-field-initializers) # USearch fills the output fields of its arguments
endif ()

add_executable(faces faces.cpp)
target_include_directories(faces SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE})
target_link_libraries(
    faces PRIVATE usearch::cpp forkunion::cpp numkong::cpp smashtable::header stringzilla::cpp cxxopts::cxxopts
                  ${ONNXRUNTIME_LIBRARY} ONNX::onnx_proto ${OpenCV_LIBS}
)
