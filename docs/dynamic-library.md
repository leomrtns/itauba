# Build and link the C library
## Install into a prefix
From the Itauba checkout, use Git, CMake 3.21 or newer and a C17 compiler. Use these commands to install shared libraries for a C or C++ application.

```sh
prefix="$PWD/build/shared-install"
cmake -S . -B build/shared -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DITAUBA_BUILD_PYTHON=OFF -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/shared --config Release --parallel
cmake --install build/shared --config Release
```

The public headers support C99. CMake builds static libraries by default. Set `ITAUBA_WITH_BAYES=OFF` to omit posterior samplers. Set `ITAUBA_BUILD_EXAMPLES=OFF` to omit the command-line examples, which already default off on Windows. For the Python extension or wheels, see [Python installation](python.md).

## Curupixa
Itauba uses a parent project's `curupixa::core` target when available. Otherwise, CMake uses an installed core if requested and builds from source by default. It fetches Curupixa's current `origin/main` independently of `git clone --recursive`. Rerun configure to refresh the fetched checkout.

| Dependency source | CMake configuration arguments |
| --- | --- |
| Upstream checkout | Default. CMake fetches it with `FetchContent`. |
| Current local checkout, including offline builds | `-DFETCHCONTENT_SOURCE_DIR_CURUPIXA=/absolute/path/to/curupixa` |
| Installed Curupixa core 0.2.1 or later | `-DCURUPIXA_USE_SYSTEM=ON -DCMAKE_PREFIX_PATH=/absolute/path/to/curupixa-prefix` |

Itauba checks the minimum Curupixa version after package discovery. This allows newer minor releases of the core, including 0.4, whose numerical API remains compatible.

## CMake consumer
Save the [model example](models.md#run-a-model-in-c) as `compare.c` in a separate directory. Create a `CMakeLists.txt` with the following contents.

```cmake
cmake_minimum_required(VERSION 3.21)
project(compare_models LANGUAGES C)
find_package(itauba CONFIG REQUIRED)
add_executable(compare compare.c)
target_link_libraries(compare PRIVATE itauba::itauba)
```

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/absolute/path/to/shared-install
cmake --build build --config Release
```

If Itauba uses a separately installed Curupixa, add both prefixes to `CMAKE_PREFIX_PATH`. Run `build/compare` on a single-configuration Unix build or look in `build/Release` with a multi-configuration generator. On Windows, add the installed `bin` directories to `PATH` at runtime. For deployment to other Unix environments, use an install run path or configure the loader to find the installed libraries.

## POSIX C compiler and pkg-config
Set `prefix` to the absolute installation path.

```sh
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cc -std=c99 compare.c $(pkg-config --cflags --libs itauba) \
  -Wl,-rpath,"$prefix/lib" -o compare
./compare
```

If the program registers an [error diagnostic handler](api.md#error-diagnostics), use `pkg-config --cflags --libs itauba curupixa-core` in the compiler command because the program calls both libraries. The CMake target `itauba::itauba` already carries the core dependency. The [ctypes example](../examples/python_api.py) loads the shared library directly from Python.

## GNU Make
On ELF systems, `make` builds the static and shared libraries and uses CMake to prepare Curupixa. The default build checks for a new upstream commit and stages the core in the build directory. Use `make WITH_PYTHON=0` for a C-only build and `make install PREFIX=/absolute/prefix` to install.

Pass the source directory to use a local Curupixa checkout.

```sh
make FETCHCONTENT_SOURCE_DIR_CURUPIXA=/absolute/path/to/curupixa
```
