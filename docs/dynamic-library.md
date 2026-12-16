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
CMake fetches Curupixa's current `origin/main` during configuration. Run configure again to refresh an existing build. A recursive clone of Itauba works with the same build steps. CMake fetches Curupixa separately. For a local or offline build, point `-DCURUPIXA_SOURCE_DIR` at a current checkout. To use an installed core explicitly, install Curupixa 0.2.1 or newer, set `-DITAUBA_USE_SYSTEM_CURUPIXA=ON` and add its prefix to `CMAKE_PREFIX_PATH`.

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

Run `build/compare` on a single-configuration Unix build or look in `build/Release` with a multi-configuration generator. On Windows, add the installed `bin` directory to `PATH` at runtime. For deployment to other Unix environments, use an install run path or configure the loader to find the installed libraries.

## POSIX C compiler and pkg-config
Set `prefix` to the absolute installation path.

```sh
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cc -std=c99 compare.c $(pkg-config --cflags --libs itauba) \
  -Wl,-rpath,"$prefix/lib" -o compare
./compare
```

If the program registers an [error diagnostic handler](api.md#error-diagnostics), use `pkg-config --cflags --libs itauba curupixa-core` in the compiler command because the program calls both libraries. The CMake target `itauba::itauba` already carries the core dependency.

On ELF systems, the GNU Make frontend builds both library variants and uses CMake to prepare Curupixa. Use `make WITH_PYTHON=0` for a C-only build and `make install PREFIX=/absolute/prefix` to install. Make checks for a new Curupixa commit when building linked targets. A local checkout can be supplied with `CURUPIXA_SOURCE_DIR=/absolute/path/to/curupixa`. The [ctypes example](../examples/python_api.py) shows how to load the shared library directly from Python.
