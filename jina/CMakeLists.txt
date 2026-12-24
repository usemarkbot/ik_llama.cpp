add_executable(jina-convert EXCLUDE_FROM_ALL convert.cpp)
target_include_directories(jina-convert PRIVATE ${PROJECT_SOURCE_DIR}/vendor ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(jina-convert PRIVATE ggml)
target_compile_features(jina-convert PRIVATE cxx_std_17)
