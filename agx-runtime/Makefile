CC ?= cc
AR ?= ar
CXX ?= c++
CFLAGS ?= -O3

TARGET ?= g13s
OUT ?= build
UAPI ?= $(OUT)/uapi
ifeq ($(TARGET),g13s)
target_macro := -DBA_G13
else ifeq ($(TARGET),g14x)
target_macro := -DBA_G14X
else ifeq ($(TARGET),g16s)
target_macro := -DBA_G16
else
$(error Unknown TARGET "$(TARGET)". Choose g13s, g14x, or g16s)
endif

mesa_rev := b55088aa4ee3004f99764d6f066a40623d61b243
uapi_headers := asahi_drm.h drm.h drm_mode.h
builddir := $(OUT)/$(TARGET)
objects := $(addprefix $(builddir)/,agx.o runtime.o)
archive := $(builddir)/libagx-runtime.a
compile_flags = $(CPPFLAGS) $(CFLAGS) -std=c11 -Wall -Wextra -Werror -fPIC $(target_macro) -Iinclude -I"$(UAPI)"

.PHONY: all check check-headers check-mock clean fetch-uapi check-uapi-path check-native FORCE
.DELETE_ON_ERROR:
all: $(archive)

$(archive): $(objects)
	$(AR) rcs "$@" $(objects)

$(builddir)/%.o: src/%.c $(builddir)/config | check-uapi-path
	$(CC) $(compile_flags) -MMD -MP -c "$<" -o "$@"

# Keep objects current when a caller changes flags or supplies a different UAPI.
shell_quote = '$(subst ','"'"',$(1))'
$(builddir)/config: Makefile FORCE
	@mkdir -p "$(@D)"
	@printf '%s\n' $(call shell_quote,$(CC) $(AR) $(compile_flags) $(LDFLAGS)) > "$@.tmp"
	@if cmp -s "$@.tmp" "$@"; then rm "$@.tmp"; else mv "$@.tmp" "$@"; fi

check-uapi-path:
	@for name in $(uapi_headers); do \
	    test -r "$(UAPI)/$$name" || { \
	        printf '%s\n' "Missing $(UAPI)/$$name. Set UAPI or run make fetch-uapi." >&2; exit 1; \
	    }; \
	done

# Fetch only when explicitly requested. UAPI can point to a separate header set.
fetch-uapi:
	@set -eu; dest="$(OUT)/uapi"; mkdir -p "$$dest"; \
	    if command -v sha256sum >/dev/null 2>&1; then \
	        checksum() { sha256sum -c "$$1"; }; \
	    else \
	        checksum() { shasum -a 256 -c "$$1"; }; \
	    fi; \
	    manifest="$(CURDIR)/uapi.sha256"; \
	    if (cd "$$dest" && checksum "$$manifest") >/dev/null 2>&1; then exit 0; fi; \
	    tmp=$$(mktemp -d "$$dest/.fetch.XXXXXX"); trap 'rm -rf "$$tmp"' 0; \
	    for name in $(uapi_headers); do \
	        curl -fsSL --retry 2 "https://raw.githubusercontent.com/omacom/mesa/$(mesa_rev)/include/drm-uapi/$$name" -o "$$tmp/$$name"; \
	    done; \
	    (cd "$$tmp" && checksum "$$manifest"); \
	    for name in $(uapi_headers); do mv "$$tmp/$$name" "$$dest/$$name"; done

check-headers:
	$(CC) $(CPPFLAGS) -Iinclude $(target_macro) -std=c11 -Wall -Wextra -Werror -fsyntax-only tests/headers.c
	$(CXX) $(CPPFLAGS) -Iinclude $(target_macro) -std=c++17 -Wall -Wextra -Werror -x c++ -fsyntax-only tests/headers.c

$(builddir)/smoke: tests/smoke.c $(archive)
	$(CC) $(compile_flags) "$<" "$(archive)" $(LDFLAGS) -o "$@"

$(builddir)/test-runtime-archive: tests/test-runtime.c $(archive)
	$(CC) $(compile_flags) -UNDEBUG -Isrc "$<" "$(archive)" $(LDFLAGS) -o "$@"

$(builddir)/test-runtime-mock: tests/test-runtime.c $(builddir)/runtime.o
	$(CC) $(compile_flags) -UNDEBUG -Isrc "$<" "$(builddir)/runtime.o" $(LDFLAGS) -o "$@"

$(builddir)/test-chips: tests/test-chips.c $(archive)
	$(CC) $(compile_flags) -UNDEBUG -Isrc "$<" "$(archive)" -Wl,--wrap=ioctl $(LDFLAGS) -o "$@"

check: check-headers $(builddir)/smoke $(builddir)/test-runtime-archive $(builddir)/test-chips
	"$(builddir)/smoke"
	"$(builddir)/test-runtime-archive"
	"$(builddir)/test-chips"

check-mock: $(builddir)/test-runtime-mock
	"$(builddir)/test-runtime-mock"

# Rebuild the checked-in GPU programs from generator/ and compare. Linux only, builds part of Mesa.
check-native:
	./generator/generate.sh $(mesa_rev) "$(OUT)/native"
	cmp "$(OUT)/native/native.h" src/native.h
	cmp "$(OUT)/native/native_g14x.h" src/native_g14x.h
	cmp "$(OUT)/native/native_m4.h" src/native_m4.h

clean:
	rm -f "$(archive)" $(objects) $(objects:.o=.d) "$(builddir)/config" "$(builddir)/config.tmp" "$(builddir)/smoke" "$(builddir)/test-runtime-archive" "$(builddir)/test-runtime-mock" "$(builddir)/test-chips"

-include $(objects:.o=.d)
