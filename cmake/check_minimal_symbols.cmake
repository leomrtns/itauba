# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
# Check actual linked symbols, rather than infer independence from includes.
execute_process(COMMAND "${NM}" "${CONSUMER}" RESULT_VARIABLE status OUTPUT_VARIABLE symbols ERROR_VARIABLE error)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "Cannot inspect static consumer: ${error}")
endif()
if(PYTHON_EXTENSION)
  if(symbols MATCHES "[ \t][A-Za-z?][ \t]+_?crpx_(tree|topology|reconcil|bipartition|paralog)")
    message(FATAL_ERROR "The Python extension pulled Curupixa tree-domain symbols")
  endif()
elseif(symbols MATCHES "[ \t][A-Za-z?][ \t]+_?(ita_(bayes|pca|extract|vca|fippi|kalman|svd|rng)|crpx_(tree|topology|reconcil|svd|rng|splitmix))")
  message(FATAL_ERROR "A minimal consumer pulled unrelated inference/decomposition/random symbols")
endif()
