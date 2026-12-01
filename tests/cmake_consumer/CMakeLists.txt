# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.18)
project(itauba_external_consumer LANGUAGES C)
find_package(itauba CONFIG REQUIRED)
add_executable(itauba_external_consumer ../consumer_signal.c)
target_link_libraries(itauba_external_consumer PRIVATE itauba::itauba)
enable_testing()
add_test(NAME external_signal_consumer COMMAND itauba_external_consumer)
