# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
execute_process(COMMAND "${NM}" "${CONSUMER}" RESULT_VARIABLE status OUTPUT_VARIABLE symbols ERROR_VARIABLE error)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "Cannot inspect static consumer: ${error}")
endif()
if(symbols MATCHES "[ \t][A-Za-z?][ \t]+_?ita_bayes")
  message(FATAL_ERROR "A signal-only consumer pulled Bayesian symbols")
endif()
