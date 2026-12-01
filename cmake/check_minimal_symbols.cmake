# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
# Check actual linked symbols, rather than infer independence from includes.
execute_process(COMMAND "${NM}" "${CONSUMER}" RESULT_VARIABLE status OUTPUT_VARIABLE symbols ERROR_VARIABLE error)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "Cannot inspect static consumer: ${error}")
endif()
if(symbols MATCHES "[ \t][A-Za-z?][ \t]+_?ita_(bayes|pca|extract|vca|fippi|kalman|svd|rng)")
  message(FATAL_ERROR "A minimal consumer pulled unrelated inference/decomposition/random symbols")
endif()
