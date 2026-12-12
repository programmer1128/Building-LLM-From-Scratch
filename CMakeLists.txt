cmake_minimum_required(VERSION 3.24)
project(BuildingGPTFromScratch LANGUAGES CXX C)

# ==============================================================================
# Compiler & Global Build Configuration
# ==============================================================================
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release, Debug, RelWithDebInfo)" FORCE)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# ==============================================================================
# Optional Library Toggles (Activated via ./runproject flags)
# ==============================================================================
option(GPT_USE_EIGEN   "1: Enable Eigen3 linear algebra library"          OFF)
option(GPT_USE_OPENNN  "2: Enable OpenNN neural network library"         OFF)
option(GPT_USE_GTEST   "3: Enable GoogleTest suite & CTest"              OFF)
option(GPT_USE_OPENMP  "4: Enable OpenMP CPU multi-threading"            OFF)
option(GPT_USE_BLAS    "5: Enable OpenBLAS / BLAS acceleration"          OFF)
option(GPT_USE_JSON    "6: Enable nlohmann_json (manifests & configs)"   OFF)
option(GPT_STRICT_LIBS "Fail if an explicitly requested library is missing" ON)

# ==============================================================================
# Automatic Source & Header Discovery
# ==============================================================================
# Automatically picks up new .cpp/.h/.hpp files added anywhere in the project
# without manually editing CMakeLists.txt.
file(GLOB_RECURSE GPT_ALL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

file(GLOB_RECURSE GPT_ALL_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp"
)

set(GPT_CORE_SOURCES "")
foreach(src_file IN LISTS GPT_ALL_SOURCES)
    file(RELATIVE_PATH rel_path "${CMAKE_CURRENT_SOURCE_DIR}" "${src_file}")

    # Exclude build artifacts, virtualenvs, context/docs, tests, and standalone mains
    if(rel_path MATCHES "^(build|testing|tests|\\.venv|\\.git|\\.agent-context|\\.cache|model_building)/")
        continue()
    endif()
    # Exclude superseded prototypes that conflict with active modules
    if(rel_path MATCHES "^exp/DataLoaders/" OR
       rel_path STREQUAL "exp/tokenizers/SimpleTokenizer.cpp" OR
       rel_path STREQUAL "exp/tokenizers/main.cpp" OR
       rel_path STREQUAL "main.cpp")
        continue()
    endif()

    list(APPEND GPT_CORE_SOURCES "${src_file}")
endforeach()

# If production tokenizers/ is populated with BPE_Tokenizer.cpp, skip exp/tokenizers/ duplicate
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tokenizers/BPE_Tokenizer.cpp")
    list(FILTER GPT_CORE_SOURCES EXCLUDE REGEX "^${CMAKE_CURRENT_SOURCE_DIR}/exp/tokenizers/")
endif()

# Collect all active header directories automatically (root first for qualified includes)
set(GPT_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}")
foreach(hdr_file IN LISTS GPT_ALL_HEADERS)
    file(RELATIVE_PATH rel_hdr "${CMAKE_CURRENT_SOURCE_DIR}" "${hdr_file}")
    if(rel_hdr MATCHES "^(build|testing|tests|\\.venv|\\.git|\\.agent-context|\\.cache|model_building|exp/DataLoaders)/")
        continue()
    endif()
    get_filename_component(hdr_dir "${hdr_file}" DIRECTORY)
    list(APPEND GPT_INCLUDE_DIRS "${hdr_dir}")
endforeach()
list(REMOVE_DUPLICATES GPT_INCLUDE_DIRS)

# ==============================================================================
# Core Library Target (Links Foundation + Selected Libraries Automatically)
# ==============================================================================
add_library(gpt_core STATIC ${GPT_CORE_SOURCES})
target_include_directories(gpt_core PUBLIC ${GPT_INCLUDE_DIRS})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(gpt_core PRIVATE -Wall -Wextra)
endif()

# Core foundation dependencies always required by existing project headers/sources
find_package(Threads REQUIRED)
target_link_libraries(gpt_core PUBLIC Threads::Threads)

find_package(Boost 1.81 CONFIG REQUIRED)
target_link_libraries(gpt_core PUBLIC Boost::headers)

find_package(tomlplusplus CONFIG QUIET)
if(tomlplusplus_FOUND)
    target_link_libraries(gpt_core PUBLIC tomlplusplus::tomlplusplus)
else()
    find_path(TOMLPLUSPLUS_INCLUDE_DIR toml++/toml.hpp)
    if(TOMLPLUSPLUS_INCLUDE_DIR)
        target_include_directories(gpt_core PUBLIC "${TOMLPLUSPLUS_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "toml++ (toml++/toml.hpp) is required by DataLoaderConfig but was not found.")
    endif()
endif()

set(GPT_ACTIVE_LIBS "Threads" "Boost::headers" "toml++")

# Helper macro for missing optional libraries
macro(gpt_missing_library label detail)
    if(GPT_STRICT_LIBS)
        message(FATAL_ERROR "${label} was requested, but was not found on this system. ${detail}")
    else()
        message(WARNING "[skip] ${label} requested via 'all', but not found on this system. ${detail}")
    endif()
endmacro()

# [1] Eigen3
if(GPT_USE_EIGEN)
    find_package(Eigen3 CONFIG QUIET)
    if(Eigen3_FOUND)
        target_link_libraries(gpt_core PUBLIC Eigen3::Eigen)
        target_compile_definitions(gpt_core PUBLIC GPT_HAS_EIGEN=1)
        list(APPEND GPT_ACTIVE_LIBS "Eigen3")
    else()
        gpt_missing_library("Eigen3 (flag 1)" "Install eigen3-devel / libeigen3-dev.")
    endif()
endif()

# [2] OpenNN
if(GPT_USE_OPENNN)
    find_package(opennn CONFIG QUIET)
    if(opennn_FOUND)
        target_link_libraries(gpt_core PUBLIC opennn::opennn)
        target_compile_definitions(gpt_core PUBLIC GPT_HAS_OPENNN=1)
        list(APPEND GPT_ACTIVE_LIBS "OpenNN")
    else()
        find_path(OPENNN_INCLUDE_DIR NAMES opennn.h opennn/opennn.h)
        find_library(OPENNN_LIBRARY NAMES opennn)
        if(OPENNN_INCLUDE_DIR AND OPENNN_LIBRARY)
            target_include_directories(gpt_core PUBLIC "${OPENNN_INCLUDE_DIR}")
            target_link_libraries(gpt_core PUBLIC "${OPENNN_LIBRARY}")
            target_compile_definitions(gpt_core PUBLIC GPT_HAS_OPENNN=1)
            list(APPEND GPT_ACTIVE_LIBS "OpenNN")
        else()
            gpt_missing_library("OpenNN (flag 2)" "Build/install OpenNN or provide its CMake prefix.")
        endif()
    endif()
endif()

# [4] OpenMP
if(GPT_USE_OPENMP)
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(gpt_core PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(gpt_core PUBLIC GPT_HAS_OPENMP=1)
        list(APPEND GPT_ACTIVE_LIBS "OpenMP")
    else()
        gpt_missing_library("OpenMP (flag 4)" "Install libomp / libgomp development support.")
    endif()
endif()

# [5] OpenBLAS / BLAS
if(GPT_USE_BLAS)
    find_library(GPT_OPENBLAS_LIB NAMES openblas flexiblas blas)
    find_path(GPT_CBLAS_INC NAMES cblas.h PATH_SUFFIXES openblas flexiblas)
    if(GPT_OPENBLAS_LIB)
        if(GPT_CBLAS_INC)
            target_include_directories(gpt_core PUBLIC "${GPT_CBLAS_INC}")
        endif()
        target_link_libraries(gpt_core PUBLIC "${GPT_OPENBLAS_LIB}")
        target_compile_definitions(gpt_core PUBLIC GPT_HAS_BLAS=1)
        list(APPEND GPT_ACTIVE_LIBS "BLAS(${GPT_OPENBLAS_LIB})")
    else()
        gpt_missing_library("OpenBLAS/BLAS (flag 5)" "Install openblas-devel / libopenblas-dev.")
    endif()
endif()

# [6] nlohmann_json
if(GPT_USE_JSON)
    find_package(nlohmann_json CONFIG QUIET)
    if(nlohmann_json_FOUND)
        target_link_libraries(gpt_core PUBLIC nlohmann_json::nlohmann_json)
        target_compile_definitions(gpt_core PUBLIC GPT_HAS_JSON=1)
        list(APPEND GPT_ACTIVE_LIBS "nlohmann_json")
    else()
        gpt_missing_library("nlohmann_json (flag 6)" "Install json-devel / nlohmann-json3-dev.")
    endif()
endif()

# ==============================================================================
# Main Application Executable
# ==============================================================================
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
    add_executable(gpt_app "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
    target_compile_definitions(gpt_app PRIVATE GPT_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(gpt_app PRIVATE gpt_core)
endif()

# ==============================================================================
# [3] GoogleTest & Auto-Discovered Unit Tests
# ==============================================================================
if(GPT_USE_GTEST)
    find_package(GTest CONFIG QUIET)
    if(GTest_FOUND)
        enable_testing()
        include(GoogleTest)
        list(APPEND GPT_ACTIVE_LIBS "GTest")

        # Auto-discover tests in tests/ (any *Test.cpp or *_test.cpp)
        file(GLOB_RECURSE GPT_ROOT_TEST_FILES CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/*Test.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/*_test.cpp"
        )
        foreach(test_src IN LISTS GPT_ROOT_TEST_FILES)
            get_filename_component(test_name "${test_src}" NAME_WE)
            add_executable("${test_name}" "${test_src}")
            target_compile_definitions("${test_name}" PRIVATE GPT_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
            target_link_libraries("${test_name}" PRIVATE gpt_core GTest::gtest_main)
            gtest_discover_tests("${test_name}")
        endforeach()

        # Include existing DataLoader & DataLoaderConfig unit test suite
        file(GLOB GPT_DATALOADER_TEST_FILES CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/testing/DataLoaders_Testing/*Test.cpp"
        )
        if(GPT_DATALOADER_TEST_FILES)
            add_executable(dataloader_tests ${GPT_DATALOADER_TEST_FILES})
            target_compile_definitions(dataloader_tests PRIVATE GPT_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
            target_link_libraries(dataloader_tests PRIVATE gpt_core GTest::gtest_main)
            gtest_discover_tests(dataloader_tests)
        endif()
    else()
        gpt_missing_library("GTest (flag 3)" "Install gtest-devel / libgtest-dev.")
    endif()
endif()

# ==============================================================================
# Configuration Summary
# ==============================================================================
list(LENGTH GPT_CORE_SOURCES GPT_SRC_COUNT)
list(LENGTH GPT_INCLUDE_DIRS GPT_INC_COUNT)
message(STATUS "BuildingGPTFromScratch (${CMAKE_BUILD_TYPE}, C++${CMAKE_CXX_STANDARD}):")
message(STATUS "  Core sources auto-linked : ${GPT_SRC_COUNT} files")
message(STATUS "  Include dirs auto-added  : ${GPT_INC_COUNT} dirs")
message(STATUS "  Active libraries         : ${GPT_ACTIVE_LIBS}")
