cmake_minimum_required(VERSION 3.18)
project(federated_diabetes LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(federated_client src/client_module.cpp)
target_include_directories(federated_client PRIVATE src)

add_executable(coordinator_server src/coordinator_server.cpp)
target_include_directories(coordinator_server PRIVATE src)
if(WIN32)
    target_link_libraries(coordinator_server PRIVATE ws2_32)
    target_link_libraries(federated_client PRIVATE ws2_32)
endif()

set_target_properties(federated_client PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>")
set_target_properties(coordinator_server PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>")
