# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
CC ?= cc
AR ?= ar
CXX ?= c++
PREFIX ?= /usr/local
DESTDIR ?=
WITH_BAYES ?= 1
WITH_EXAMPLES ?= 1
WITH_PYTHON ?= 1
PYTHON ?= python3
CMAKE ?= cmake
# Supply a checkout for offline builds; otherwise CMake updates from upstream.
FETCHCONTENT_SOURCE_DIR_CURUPIXA ?=
BUILD ?= build
FOUNDATION_BUILD := $(BUILD)/foundation
CORE_PREFIX := $(abspath $(BUILD)/foundation-installed)
CORE_LIBRARY := $(CORE_PREFIX)/lib/libcurupixa_core.a
CPPFLAGS += -Iinclude -I$(CORE_PREFIX)/include -DITAUBA_WITH_BAYES=$(WITH_BAYES)
CFLAGS ?= -O2 -g
CFLAGS += -std=c99 -Wall -Wextra -Wpedantic -fPIC
LDLIBS += -lm
LDLIBS := $(CORE_LIBRARY) $(LDLIBS)
SOURCES := $(wildcard src/*.c)
TEST_SOURCES := $(wildcard tests/test_*.c)
ifeq ($(WITH_BAYES),0)
SOURCES := $(filter-out $(wildcard src/bayes*.c),$(SOURCES))
TEST_SOURCES := $(filter-out $(wildcard tests/test_bayes*.c),$(TEST_SOURCES))
ALLOCATION_CHECK :=
else
ALLOCATION_SOURCES := $(wildcard tests/check_allocation*.c)
ALLOCATION_CHECK := $(patsubst tests/%.c,$(BUILD)/%,$(ALLOCATION_SOURCES))
endif
OBJECTS := $(patsubst src/%.c,$(BUILD)/%.o,$(SOURCES))
HEADERS := $(wildcard include/itauba/*.h) include/itauba.h $(wildcard src/*.h)
TESTS := $(patsubst tests/%.c,$(BUILD)/%,$(TEST_SOURCES))
EXAMPLE_SOURCES := $(filter-out examples/text_matrix.c,$(wildcard examples/*.c))
ifeq ($(WITH_BAYES),0)
EXAMPLE_SOURCES := $(filter-out $(wildcard examples/bayes*.c),$(EXAMPLE_SOURCES))
endif
EXAMPLES := $(patsubst examples/%.c,$(BUILD)/itauba-%,$(EXAMPLE_SOURCES))
ifeq ($(WITH_EXAMPLES),0)
EXAMPLES :=
endif

.PHONY: all check check-python check-docs check-headers check-modules examples python install check-install sanitize clean FORCE
all: $(BUILD)/libitauba.a $(BUILD)/libitauba.so examples $(if $(filter 1,$(WITH_PYTHON)),python)

$(BUILD):
	mkdir -p $@

# Bootstrap just the independently installable foundation. The numerical library
# has no Python dependency; WITH_PYTHON=0 never requests Python development files.
# Configure on each invocation so the cached source follows the upstream branch.
$(CORE_LIBRARY): FORCE | $(BUILD)
	$(CMAKE) -S . -B $(FOUNDATION_BUILD) -DCMAKE_BUILD_TYPE=Release \
		-DITAUBA_BUILD_PYTHON=OFF -DITAUBA_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=OFF \
		-DCURUPIXA_USE_SYSTEM=OFF -DFETCHCONTENT_SOURCE_DIR_CURUPIXA='$(FETCHCONTENT_SOURCE_DIR_CURUPIXA)' \
		-DCMAKE_INSTALL_PREFIX='$(CORE_PREFIX)' -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_MESSAGE=LAZY -DCMAKE_C_FLAGS='$(CFLAGS)'
	$(CMAKE) --build $(FOUNDATION_BUILD) --target curupixa_core
	$(CMAKE) --install $(FOUNDATION_BUILD)/_deps/curupixa-build

# Changing module selection in the same BUILD directory must replace the archive,
# since ar otherwise retains members removed from its input list.
$(BUILD)/.module-config: FORCE | $(BUILD)
	@printf '%s\n' 'WITH_BAYES=$(WITH_BAYES)' > $@.tmp
	@if ! cmp -s $@.tmp $@; then mv $@.tmp $@; else $(RM) $@.tmp; fi

$(BUILD)/%.o: src/%.c $(HEADERS) $(BUILD)/.module-config $(CORE_LIBRARY) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/libitauba.a: $(OBJECTS) $(BUILD)/.module-config
	$(RM) $@
	$(AR) rcs $@ $(OBJECTS)

$(BUILD)/libitauba.so: $(OBJECTS) $(BUILD)/.module-config
	$(CC) $(LDFLAGS) -shared -Wl,-soname,libitauba.so -o $@ $(OBJECTS) $(LDLIBS)

$(BUILD)/test_%: tests/test_%.c $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) -Isrc $(CFLAGS) $< $(BUILD)/libitauba.a $(LDFLAGS) $(LDLIBS) -o $@

$(ALLOCATION_CHECK): $(BUILD)/%: tests/%.c $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) -Isrc $(CFLAGS) $< $(BUILD)/libitauba.a $(LDFLAGS) -Wl,--wrap=malloc,--wrap=calloc,--wrap=free $(LDLIBS) -o $@

examples: $(EXAMPLES)

# Link the same foundation just installed by the C build into the extension.
python: $(CORE_LIBRARY)
	$(CMAKE) -S . -B $(BUILD)/python-build -DCMAKE_BUILD_TYPE=Release \
		-DITAUBA_BUILD_PYTHON=ON -DITAUBA_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
		-DITAUBA_WITH_BAYES=$(if $(filter 0,$(WITH_BAYES)),OFF,ON) -DCURUPIXA_USE_SYSTEM=ON -DFETCHCONTENT_SOURCE_DIR_CURUPIXA= \
		-Dcurupixa_DIR='$(CORE_PREFIX)/lib/cmake/curupixa' -DPython3_EXECUTABLE='$(shell command -v $(PYTHON))'
	$(CMAKE) --build $(BUILD)/python-build --target _native

$(BUILD)/itauba-%: examples/%.c examples/text_matrix.c examples/text_matrix.h $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iexamples $< examples/text_matrix.c $(BUILD)/libitauba.a $(LDFLAGS) $(LDLIBS) -o $@

check: $(TESTS) $(ALLOCATION_CHECK) check-headers check-modules
	@test -n "$(TESTS)" || { echo 'No C tests found'; exit 1; }
	@set -e; for test in $(TESTS); do echo "Running $$test"; "$$test"; done
	$(if $(ALLOCATION_CHECK),@set -e; for test in $(ALLOCATION_CHECK); do "$$test"; done,@echo 'Bayesian-disabled build: full-library allocation sweep is not selected')

check-headers: | $(BUILD)
	CC='$(CC)' CXX='$(CXX)' CPPFLAGS='$(CPPFLAGS)' sh tests/check_headers.sh

$(BUILD)/consumer-signal: tests/consumer_signal.c $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(BUILD)/libitauba.a $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD)/consumer-metrics: tests/consumer_metrics.c $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(BUILD)/libitauba.a $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD)/consumer-uncertainty: tests/consumer_uncertainty.c $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(BUILD)/libitauba.a $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD)/consumer-compatibility: tests/consumer_compatibility.c $(HEADERS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $@

$(BUILD)/consumer-compatibility-reverse: tests/consumer_compatibility.c $(HEADERS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DITAUBA_COMPAT_REVERSE $< -o $@

check-modules: $(BUILD)/consumer-signal $(BUILD)/consumer-metrics $(BUILD)/consumer-uncertainty $(BUILD)/consumer-compatibility $(BUILD)/consumer-compatibility-reverse
	@set -e; for consumer in $^; do "$$consumer"; done
	@set -e; for consumer in $(filter-out $(BUILD)/consumer-compatibility%,$^); do \
		$(CMAKE) -DCONSUMER="$$consumer" -P cmake/check_minimal_symbols.cmake; done

# Optional maintainer check; ordinary library builds/C tests need no Python.
check-docs:
	$(PYTHON) tests/check_api_docs.py
	$(PYTHON) tools/module_map.py
	$(PYTHON) tools/test_module_map_paths.py

ifeq ($(WITH_BAYES),0)
check-python:
	@echo 'The complete Python reference suite requires WITH_BAYES=1; use make check for the selected deterministic modules.'
else
check-python: $(BUILD)/libitauba.so
	$(PYTHON) tests/reference_checks.py $(abspath $(BUILD)/libitauba.so)
	$(PYTHON) tests/extension_checks.py $(abspath $(BUILD)/libitauba.so)
endif

install: all
	install -d $(DESTDIR)$(PREFIX)/include/itauba $(DESTDIR)$(PREFIX)/lib/pkgconfig $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/share/doc/itauba
	install -m 644 include/itauba.h $(DESTDIR)$(PREFIX)/include/
	install -m 644 include/itauba/*.h $(DESTDIR)$(PREFIX)/include/itauba/
	install -m 644 $(BUILD)/libitauba.a $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(BUILD)/libitauba.so $(DESTDIR)$(PREFIX)/lib/
	cp -R $(CORE_PREFIX)/include/curupixa $(DESTDIR)$(PREFIX)/include/
	install -m 644 $(CORE_LIBRARY) $(DESTDIR)$(PREFIX)/lib/
	cp -R $(CORE_PREFIX)/lib/cmake $(DESTDIR)$(PREFIX)/lib/
	install -m 644 $(CORE_PREFIX)/lib/pkgconfig/curupixa-core.pc $(DESTDIR)$(PREFIX)/lib/pkgconfig/
	install -d $(DESTDIR)$(PREFIX)/share/licenses
	cp -R $(CORE_PREFIX)/share/licenses/curupixa $(DESTDIR)$(PREFIX)/share/licenses/
	$(if $(EXAMPLES),install -m 755 $(EXAMPLES) $(DESTDIR)$(PREFIX)/bin/,@echo 'Examples disabled')
	install -m 644 LICENSE $(DESTDIR)$(PREFIX)/share/doc/itauba/
	install -d $(DESTDIR)$(PREFIX)/share/doc/itauba/assets
	install -m 644 assets/logo.itauba-vector.svg assets/logo.itauba-vector-dark.svg assets/readme.txt $(DESTDIR)$(PREFIX)/share/doc/itauba/assets/
	install -m 644 README.md $(DESTDIR)$(PREFIX)/share/doc/itauba/README-project.md
	cd docs && find . -type f \( -name '*.md' -o -name '*.html' -o -name '*.css' -o -name '*.png' -o -name '*.py' -o -name '*.c' -o -name '.nojekyll' \) \
		-exec sh -c 'target=$$1; shift; for source do dest="$$target/$$source"; install -d "$${dest%/*}" && install -m 644 "$$source" "$$dest" || exit; done' sh '$(abspath $(DESTDIR)$(PREFIX))/share/doc/itauba' {} +
	install -m 644 $(FOUNDATION_BUILD)/itauba.pc $(DESTDIR)$(PREFIX)/lib/pkgconfig/
	$(if $(filter 1,$(WITH_PYTHON)),DESTDIR='$(DESTDIR)' $(CMAKE) --install $(BUILD)/python-build --prefix '$(PREFIX)',@echo 'C-only installation selected')

check-install: all
	$(MAKE) install PREFIX=$(abspath $(BUILD)/installed)
	$(CC) -std=c99 -Wall -Wextra -Werror -I$(abspath $(BUILD)/installed/include) tests/consumer.c -L$(abspath $(BUILD)/installed/lib) -Wl,-rpath,$(abspath $(BUILD)/installed/lib) -litauba -lm -o $(BUILD)/consumer
	$(BUILD)/consumer
	$(CXX) -std=c++11 -Wall -Wextra -Werror -I$(abspath $(BUILD)/installed/include) tests/consumer.cpp -L$(abspath $(BUILD)/installed/lib) -Wl,-rpath,$(abspath $(BUILD)/installed/lib) -litauba -o $(BUILD)/consumer-cpp
	$(BUILD)/consumer-cpp

sanitize:
	$(MAKE) BUILD=$(BUILD)/sanitize WITH_PYTHON=0 CFLAGS='-O1 -g -std=c99 -Wall -Wextra -Wpedantic -fPIC -fsanitize=address,undefined -fno-omit-frame-pointer' LDFLAGS='-fsanitize=address,undefined' check

clean:
	$(RM) $(OBJECTS) $(BUILD)/libitauba.a $(BUILD)/libitauba.so $(TESTS) $(EXAMPLES) $(ALLOCATION_CHECK) $(BUILD)/consumer $(BUILD)/consumer-cpp $(BUILD)/consumer-signal $(BUILD)/.module-config
