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
else ifeq ($(TARGET),g15s)
target_macro := -DBA_G15S
else ifeq ($(TARGET),g16s)
target_macro := -DBA_G16
else
$(error Unknown TARGET "$(TARGET)". Choose g13s, g14x, g15s, or g16s)
endif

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
	@set -eu; . ./mesa.sh; for name in $$uapi_headers; do \
	    test -r "$(UAPI)/$$name" || { \
	        printf '%s\n' "Missing $(UAPI)/$$name. Set UAPI or run make fetch-uapi." >&2; exit 1; \
	    }; \
	done

# Fetch only when explicitly requested. UAPI can point to a separate header set.
fetch-uapi:
	@set -eu; AGX_RUNTIME="$(CURDIR)"; . ./mesa.sh; read_mesa_pin; \
	    dest="$(OUT)/uapi"; mkdir -p "$$dest"; \
	    if check_uapi "$$dest" >/dev/null 2>&1; then exit 0; fi; \
	    tmp=$$(mktemp -d "$$dest/.fetch.XXXXXX"); trap 'rm -rf "$$tmp"' 0; \
	    for name in $$uapi_headers; do \
	        curl -fsSL --retry 2 "https://raw.githubusercontent.com/omacom/mesa/$$mesa_rev/include/drm-uapi/$$name" -o "$$tmp/$$name"; \
	    done; \
	    check_uapi "$$tmp"; \
	    for name in $$uapi_headers; do mv "$$tmp/$$name" "$$dest/$$name"; done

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

# The real agx.c and runtime.c on a fake render node (tests/mock-drm.h), with a clock the test moves.
$(builddir)/test-fence: tests/test-fence.c tests/mock-drm.h $(archive)
	$(CC) $(compile_flags) -UNDEBUG -Isrc -Itests "$<" "$(archive)" -Wl,--wrap=ioctl -Wl,--wrap=open -Wl,--wrap=clock_gettime $(LDFLAGS) -o "$@"

$(builddir)/test-render: tests/test-render.c tests/mock-drm.h $(archive)
	$(CC) $(compile_flags) -UNDEBUG -Isrc -Itests "$<" "$(archive)" -Wl,--wrap=ioctl,--wrap=open,--wrap=clock_gettime,--wrap=scandir $(LDFLAGS) -o "$@"

check: $(builddir)/test-render check-headers $(builddir)/smoke $(builddir)/test-runtime-archive $(builddir)/test-chips $(builddir)/test-fence
	"$(builddir)/test-render"
	"$(builddir)/smoke"
	"$(builddir)/test-runtime-archive"
	"$(builddir)/test-chips"
	"$(builddir)/test-fence"

check-mock: $(builddir)/test-runtime-mock
	"$(builddir)/test-runtime-mock"

# Rebuild the checked-in GPU programs from generator/ and compare. Linux only, builds part of Mesa.
check-native:
	./generator/generate.sh "$(OUT)/native"
	cmp "$(OUT)/native/native.h" src/native.h
	cmp "$(OUT)/native/native_g14x.h" src/native_g14x.h
	cmp "$(OUT)/native/native_g15s.h" src/native_g15s.h
	cmp "$(OUT)/native/native_m4.h" src/native_m4.h

clean:
	rm -f "$(archive)" $(objects) $(objects:.o=.d) "$(builddir)/config" "$(builddir)/config.tmp" "$(builddir)/smoke" "$(builddir)/test-runtime-archive" "$(builddir)/test-runtime-mock" "$(builddir)/test-chips" "$(builddir)/test-fence" "$(builddir)/test-render"

-include $(objects:.o=.d)
