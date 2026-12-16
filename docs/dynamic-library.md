# Build and link the shared library
## Install into a prefix
The following commands use a C17 compiler and CMake 3.21 or newer. Run them from the Itauba checkout. The public headers support C99 and C++ consumers. This build needs no Python development headers.

```sh
prefix="$PWD/build/shared-install"
cmake -S . -B build/shared -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DITAUBA_BUILD_PYTHON=OFF -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/shared --parallel
cmake --install build/shared
```

The default configure step fetches Curupixa's current `origin/main` and builds its numerical core. Rerun configure to refresh that source. For coordinated development or an offline build, supply the existing checkout with `-DCURUPIXA_SOURCE_DIR=/absolute/path/to/curupixa`. To use a compatible installed core explicitly, pass `-DITAUBA_USE_SYSTEM_CURUPIXA=ON` and add its installation prefix to `CMAKE_PREFIX_PATH`. See [architecture and dependencies](architecture.md).

## CMake consumer
In a separate directory, save the [first model example](models.md#run-a-model-in-c) as `compare.c` and use this `CMakeLists.txt`.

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

Run `build/compare` with a single-configuration Unix generator. With a multi-configuration generator, use the executable under `build/Release`. On Windows, put the installation's `bin` directory on `PATH` at runtime. The imported target supplies a platform-appropriate import library and transitive dependencies. On Unix, CMake normally adds a build-tree run path for this linked executable. For deployment, set an install run path or use the platform's loader configuration.

## POSIX C compiler and pkg-config
Set `prefix` to the absolute path used for installation. The `-Wl,-rpath` argument embeds a library search directory in the executable on Linux and macOS.

```sh
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cc -std=c99 compare.c $(pkg-config --cflags --libs itauba) \
  -Wl,-rpath,"$prefix/lib" -o compare
./compare
```

If linking additional libraries that directly call Curupixa, declare their own dependency on Curupixa's core. Programs using only the Itauba dispatcher include `<itauba/model.h>` and release results with `ita_model_result_free`. The [C storage guide](api.md) describes the row-major layout, result lifetime and recoverable statuses. For a raw foreign-function example that loads the shared object by path, see [the ctypes example](../examples/python_api.py).
