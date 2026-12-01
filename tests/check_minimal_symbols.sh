#!/bin/sh
# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
# Reject unrelated numerical domains in each small statically linked consumer.
set -eu
if ! command -v nm >/dev/null 2>&1; then
  echo 'nm unavailable: optional linked-symbol inspection was not run'
  exit 0
fi
symbols=$(nm "$1")
if printf '%s\n' "$symbols" | LC_ALL=C grep -E ' [A-Za-z?] _?(ita_(bayes|pca|extract|vca|fippi|kalman|svd|rng)|crpx_(tree|topology|reconcil|svd|rng|splitmix))' >/dev/null; then
  echo 'A minimal static consumer pulled an unrelated inference/decomposition/random symbol' >&2
  exit 1
fi
echo 'Minimal static consumer contains no inference/decomposition/random symbols'
