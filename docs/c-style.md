# C layout
Use two-space indentation and put the return type above a function definition. Leave a space before function parentheses in C sources. Aim for 120 columns for code and 140 for block-comment prose. Keep short control flow on one line when the full body is easy to read. Block comments end on their final content line.

```c
/* Reuse the input scale when computing the threshold. */
if (!result) return ITA_ALLOC;
```

## Apply the formatter
Use clang-format 19 with the repository post-pass. Supply file paths to format only selected files.

```sh
python3 tools/format_c.py --clang-format /path/to/clang-format
python3 tools/format_c.py --check --clang-format /path/to/clang-format
```

With no explicit path, the script looks for clang-format in `PATH`. See the [maintainer guide](development.md) for the documentation and source-map checks.
