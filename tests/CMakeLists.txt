add_executable(test_version test_version.c)
target_link_libraries(test_version PRIVATE tinyembed::tinyembed)
tinyembed_set_warnings(test_version)
add_test(NAME version COMMAND test_version)
