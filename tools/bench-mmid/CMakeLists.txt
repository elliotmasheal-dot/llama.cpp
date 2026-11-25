# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# sources

set(TARGET llama-bench-mmid)

add_executable(${TARGET} bench_mmid.c)
target_link_libraries(${TARGET} PRIVATE ggml ggml-base ggml-cpu)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/ggml/include)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
