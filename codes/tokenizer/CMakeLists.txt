cmake_minimum_required(VERSION 3.10)

set(PROJ "tokenizer")
project(${PROJ} VERSION 1.0.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(EXE ${PROJ})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Ofast -march=native")

add_executable(${EXE}
    src/bpe_tokenizer.cc
    src/file_to_string.cc
    src/main.cc
    src/word_tokenizer.cc
)

target_include_directories(${EXE} PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/../include_common
)

set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/install)

install(TARGETS ${EXE}
        RUNTIME DESTINATION bin
)
