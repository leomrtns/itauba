#!/bin/sh
# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
set -eu
header_tmp=$(mktemp -d)
trap 'rm -f "$header_tmp/header.c" "$header_tmp/header.cpp" "$header_tmp/header.o"; rmdir "$header_tmp"' EXIT HUP INT TERM
CC=${CC:-cc}
CXX=${CXX:-c++}
CPPFLAGS=${CPPFLAGS:--Iinclude}
for header in include/itauba/*.h include/itauba.h; do
  include_name=${header#include/}
  printf '#include <%s>\nint main(void) { return 0; }\n' "$include_name" > "$header_tmp/header.c"
  # Tool variables intentionally undergo shell splitting, as in ordinary Make rules.
  $CC $CPPFLAGS -std=c99 -Wall -Wextra -Werror -c "$header_tmp/header.c" -o "$header_tmp/header.o"
  if command -v "$CXX" >/dev/null 2>&1; then
    printf '#include <%s>\nint main() { return 0; }\n' "$include_name" > "$header_tmp/header.cpp"
    $CXX $CPPFLAGS -std=c++11 -Wall -Wextra -Werror -c "$header_tmp/header.cpp" -o "$header_tmp/header.o"
  fi
done
printf 'Public headers compile independently in C'
if command -v "$CXX" >/dev/null 2>&1; then printf ' and C++'; fi
printf '\n'
