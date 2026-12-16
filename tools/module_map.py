#!/usr/bin/env python3
# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
"""Generate docs/source-map.md from declarations and definitions.

Run with --write after moving code. With no arguments, check the map and
check that public headers keep private includes out of downstream builds.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / "include"
SOURCE = ROOT / "src"
NAME = "curupixa" if (INCLUDE / "curupixa").is_dir() else "itauba"
DEFINITION = re.compile(r"(?m)^(?:(?:[A-Za-z_]\w*)[ \t*]+)*((?:ita|crpx)_\w+)[ \t]*\([^;{}]*\)[ \t\r\n]*\{")
DECLARATION = re.compile(r"\b((?:ita|crpx)_\w+)\s*\([^;{}]*\)\s*;")
INCLUDE_NAME = re.compile(r'#\s*include\s*"([^"]+)"')


def relative(path, base=ROOT):
    """Use forward slashes in Markdown links and C include names on every host."""
    return path.relative_to(base).as_posix()


def clean(text):
    """Remove comments and literals before looking for C symbols."""
    return re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', " ", text, flags=re.S)


def main():
    """Find the implementation files for each public header."""
    headers = sorted(INCLUDE.rglob("*.h"))
    sources = sorted(SOURCE.rglob("*.c"))
    definitions = {p: set(DEFINITION.findall(clean(p.read_text()))) for p in sources}
    errors = []
    table = [
        "# Header and implementation map", "",
        "Use this table to find the C implementation for a public header. Private headers live in `src/`.", "",
        "Regenerate with `python3 tools/module_map.py --write`.", "",
        "| Public header | Implementing sources |", "| --- | --- |",
    ]
    for header in headers:
        text = header.read_text()
        declared = set(DECLARATION.findall(clean(text)))
        # A same-name source can also provide exported data.
        same_name_source = None
        if header.is_relative_to(INCLUDE / NAME):
            same_name_source = SOURCE / header.relative_to(INCLUDE / NAME).with_suffix(".c")
        implementations = [p for p, symbols in definitions.items() if declared & symbols or p == same_name_source]
        links = ", ".join(f"[{relative(p)}](../{relative(p)})" for p in implementations)
        table.append(f"| [{relative(header, INCLUDE)}](../{relative(header)}) | {links or 'Header only'} |")
        for include in INCLUDE_NAME.findall(text):
            if "internal" in include or include.startswith("../src"):
                errors.append(f"{relative(header)}: public interface includes private header {include}")

    output = ROOT / "docs/source-map.md"
    rendered = "\n".join(table) + "\n"
    if "--write" in sys.argv:
        output.write_text(rendered)
    elif not output.exists() or output.read_text() != rendered:
        errors.append("docs/source-map.md is stale")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"{NAME}: source map for {len(headers)} public headers and {len(sources)} source files checked")


if __name__ == "__main__":
    main()
