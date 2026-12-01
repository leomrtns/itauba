# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
CC ?= cc
AR ?= ar
CXX ?= c++
PREFIX ?= /usr/local
DESTDIR ?=
BUILD ?= build
CPPFLAGS += -Iinclude
CFLAGS ?= -O2 -g
CFLAGS += -std=c99 -Wall -Wextra -Wpedantic -fPIC
LDLIBS += -lm
SOURCES := $(wildcard src/*.c)
OBJECTS := $(patsubst src/%.c,$(BUILD)/%.o,$(SOURCES))
HEADERS := $(wildcard include/itauba/*.h) include/itauba.h src/internal.h
TESTS := $(patsubst tests/%.c,$(BUILD)/%,$(wildcard tests/test_*.c))
EXAMPLES := $(BUILD)/itauba-baseline $(BUILD)/itauba-mcr

.PHONY: all check check-python examples install check-install sanitize clean
all: $(BUILD)/libitauba.a $(BUILD)/libitauba.so examples

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: src/%.c $(HEADERS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/libitauba.a: $(OBJECTS)
	$(AR) rcs $@ $^

$(BUILD)/libitauba.so: $(OBJECTS)
	$(CC) $(LDFLAGS) -shared -Wl,-soname,libitauba.so -o $@ $^ $(LDLIBS)

$(BUILD)/test_%: tests/test_%.c $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) -Isrc $(CFLAGS) $< $(BUILD)/libitauba.a $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD)/check_allocation: tests/check_allocation.c $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) -Isrc $(CFLAGS) $< $(BUILD)/libitauba.a $(LDFLAGS) -Wl,--wrap=malloc,--wrap=calloc,--wrap=free $(LDLIBS) -o $@

examples: $(EXAMPLES)

$(BUILD)/itauba-%: examples/%.c examples/text_matrix.c examples/text_matrix.h $(BUILD)/libitauba.a
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iexamples $< examples/text_matrix.c $(BUILD)/libitauba.a $(LDFLAGS) $(LDLIBS) -o $@

check: $(TESTS) $(BUILD)/check_allocation
	@test -n "$(TESTS)" || { echo 'No C tests found'; exit 1; }
	@set -e; for test in $(TESTS); do echo "Running $$test"; "$$test"; done
	$(BUILD)/check_allocation

check-python: $(BUILD)/libitauba.so
	python3 tests/reference_checks.py $(abspath $(BUILD)/libitauba.so)

install: all
	install -d $(DESTDIR)$(PREFIX)/include/itauba $(DESTDIR)$(PREFIX)/lib/pkgconfig $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/share/doc/itauba
	install -m 644 include/itauba.h $(DESTDIR)$(PREFIX)/include/
	install -m 644 include/itauba/*.h $(DESTDIR)$(PREFIX)/include/itauba/
	install -m 644 $(BUILD)/libitauba.a $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(BUILD)/libitauba.so $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(EXAMPLES) $(DESTDIR)$(PREFIX)/bin/
	install -m 644 LICENSE README.md docs/*.md $(DESTDIR)$(PREFIX)/share/doc/itauba/
	sed 's|@PREFIX@|$(PREFIX)|g' itauba.pc.in > $(BUILD)/itauba.pc
	install -m 644 $(BUILD)/itauba.pc $(DESTDIR)$(PREFIX)/lib/pkgconfig/

check-install: all
	$(MAKE) install PREFIX=$(abspath $(BUILD)/installed)
	$(CC) -std=c99 -Wall -Wextra -Werror -I$(abspath $(BUILD)/installed/include) tests/consumer.c -L$(abspath $(BUILD)/installed/lib) -Wl,-rpath,$(abspath $(BUILD)/installed/lib) -litauba -lm -o $(BUILD)/consumer
	$(BUILD)/consumer
	$(CXX) -std=c++11 -Wall -Wextra -Werror -I$(abspath $(BUILD)/installed/include) tests/consumer.cpp -L$(abspath $(BUILD)/installed/lib) -Wl,-rpath,$(abspath $(BUILD)/installed/lib) -litauba -o $(BUILD)/consumer-cpp
	$(BUILD)/consumer-cpp

sanitize:
	$(MAKE) BUILD=$(BUILD)/sanitize CFLAGS='-O1 -g -std=c99 -Wall -Wextra -Wpedantic -fPIC -fsanitize=address,undefined -fno-omit-frame-pointer' LDFLAGS='-fsanitize=address,undefined' check

clean:
	$(RM) $(OBJECTS) $(BUILD)/libitauba.a $(BUILD)/libitauba.so $(TESTS) $(EXAMPLES) $(BUILD)/check_allocation $(BUILD)/consumer $(BUILD)/consumer-cpp $(BUILD)/itauba.pc
