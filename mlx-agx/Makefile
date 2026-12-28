# SPDX-License-Identifier: MIT
CXX ?= c++
CC ?= cc
TARGET ?= g13s
AGX_RUNTIME ?= ../agx-runtime
UAPI ?= $(AGX_RUNTIME)/build/uapi
PYTHON ?= python3
MLX_DIR ?= $(shell $(PYTHON) -c 'import mlx.core as m, pathlib; print(pathlib.Path(m.__file__).parent)' 2>/dev/null)
OUT ?= build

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

PACK := $(OUT)/pack-$(TARGET).bin
SRCS_BRIDGE_CORE := mlx/agx_device.cpp mlx/agx_chip_config.cpp \
                    mlx/agx_xdma_transport.cpp mlx/agx_comm_engine.cpp mlx/agx_bridge.cpp
SRCS_BRIDGE_MOCK := $(SRCS_BRIDGE_CORE) mlx/mock_agx_driver.cpp
HEADERS_MLX := $(wildcard mlx/*.h)
BRIDGE_BUILD_ID ?= $(shell cat $(SRCS_BRIDGE_CORE) $(sort $(HEADERS_MLX)) 2>/dev/null | sha256sum | cut -c1-16)
BUILD_ID_DEF := -DMLX_AGX_BUILD_ID=\"$(BRIDGE_BUILD_ID)\"

COMMON_INC := -I$(AGX_RUNTIME)/include -I$(UAPI) -isystem $(MLX_DIR)/include -Imlx
HW_INC := -I$(AGX_RUNTIME)/include -I$(UAPI) -Imlx
COMMON_WARN := -Wall -Wextra -Werror
CXXFLAGS_BASE := -std=c++20 -O2 -pthread $(target_macro) $(BUILD_ID_DEF) $(COMMON_INC) $(COMMON_WARN)
CXXFLAGS_HW := -std=c++20 -O2 -pthread $(target_macro) $(BUILD_ID_DEF) $(HW_INC) $(COMMON_WARN)
CFLAGS_BASE := -std=c11 -O2 -pthread $(target_macro) -I$(AGX_RUNTIME)/include -I$(AGX_RUNTIME)/src -I$(UAPI) $(COMMON_WARN)
MLX_LINK := -L$(MLX_DIR)/lib -Wl,-rpath,$(MLX_DIR)/lib -lmlx -pthread

SRCS_CXX := mlx/agx_device.cpp mlx/agx_qmm.cpp mlx/agx_comm.cpp \
            mlx/mock_agx_driver.cpp mlx/mock_xdma_peer.cpp mlx/test_mlx_agx.cpp

PY_EXT := $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")' 2>/dev/null)

.PHONY: pack lib group probe-m1pro check-rpath test test-overlay test-asan test-tsan clean

# Optional real-header compile verification of the omarchy-mlx v0.7.58 overlay
# patch + agx_bridge_hook.cpp. Auto-discovers sibling ../../omarchy-mlx when present.
OMARCHY_MLX_DIR ?= $(firstword $(wildcard ../../omarchy-mlx ../omarchy-mlx))
OMARCHY_MLX_HEADERS ?= $(firstword $(wildcard ../../mlx-0.7.58-stock/mlx/include $(MLX_DIR)/include))
VULKAN_INC ?= $(firstword $(wildcard $(shell pkg-config --variable=includedir vulkan 2>/dev/null) $(if $(wildcard /usr/include/vulkan/vulkan.h),/usr/include)))

pack: $(PACK)

$(PACK): mlx/pack.py mlx/shaders/affine4_qmv.comp mlx/shaders/affine8_qmv.comp \
         mlx/shaders/comm_mlx.comp mlx/shaders/rms_norm.comp mlx/shaders/elemwise.comp \
         mlx/shaders/rope.comp mlx/shaders/sdpa_decode.comp mlx/shaders/kv_append.comp \
         mlx/shaders/cast_copy.comp mlx/shaders/reduce_router.comp \
         mlx/shaders/gdn_decode.comp
	./generate.sh $(TARGET)

$(OUT)/runtime-$(TARGET).o: $(AGX_RUNTIME)/src/runtime.c
	@mkdir -p $(OUT)
	$(CC) $(CFLAGS_BASE) -fPIC -c $< -o $@

$(OUT)/runtime-$(TARGET)-asan.o: $(AGX_RUNTIME)/src/runtime.c
	@mkdir -p $(OUT)
	$(CC) $(CFLAGS_BASE) -fPIC -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -c $< -o $@

$(OUT)/runtime-$(TARGET)-tsan.o: $(AGX_RUNTIME)/src/runtime.c
	@mkdir -p $(OUT)
	$(CC) $(CFLAGS_BASE) -fPIC -g -O1 -fsanitize=thread -fno-omit-frame-pointer -c $< -o $@

# Offline mock shared library (dlopen-tested via mlx_agx_bridge_v1 C ABI).
$(OUT)/libmlx-agx-mock.so: $(SRCS_BRIDGE_MOCK) $(HEADERS_MLX) $(OUT)/runtime-$(TARGET).o
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_BASE) -fPIC -shared -DMLX_AGX_MOCK_DRIVER=1 -I$(AGX_RUNTIME)/src \
		$(SRCS_BRIDGE_MOCK) $(OUT)/runtime-$(TARGET).o -pthread -o $@

# Real hardware shared library (links libagx-runtime.a built for TARGET).
$(AGX_RUNTIME)/build/$(TARGET)/libagx-runtime.a:
	$(MAKE) -C $(AGX_RUNTIME) TARGET=$(TARGET) UAPI=$(UAPI)

lib: $(OUT)/libmlx-agx.so

# Opt-in Python nanobind module exposing GPU-stream mlx.distributed.Group for TP2.
NB_DIR ?=
group: $(OUT)/_mlx_agx_group$(PY_EXT)

$(OUT)/_mlx_agx_group$(PY_EXT): python/agx_group.cpp
	@mkdir -p $(OUT)
	@PYINC="$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("include"))')" ; \
	 NB_DIR="$(NB_DIR)" ; \
	 if [ -z "$$NB_DIR" ]; then \
	   NB_DIR="$$($(PYTHON) -c 'import nanobind, pathlib; print(pathlib.Path(nanobind.__file__).parent)')" ; \
	 fi ; \
	 MLX_ROOT="$$($(PYTHON) -c 'import mlx.core as m, pathlib; print(pathlib.Path(m.__file__).parent)')" ; \
	 $(CXX) -std=c++20 -O2 -DNDEBUG -fPIC -fvisibility=hidden -DNB_DOMAIN=mlx \
	   -isystem "$$PYINC" -isystem "$$NB_DIR/include" -I"$$NB_DIR/ext/robin_map/include" \
	   -fno-strict-aliasing -c "$$NB_DIR/src/nb_combined.cpp" -o $(OUT)/nb_combined.o && \
	 $(CXX) -std=c++20 -O2 -DNDEBUG -fPIC -fvisibility=hidden -DNB_DOMAIN=mlx \
	   -Wall -Wextra -Werror -isystem "$$PYINC" -isystem "$$NB_DIR/include" \
	   -isystem "$$MLX_ROOT/include" -c python/agx_group.cpp -o $(OUT)/agx_group.o && \
	 $(CXX) -shared $(OUT)/agx_group.o $(OUT)/nb_combined.o \
	   -L"$$MLX_ROOT/lib" -Wl,-rpath,'$$ORIGIN:$$ORIGIN/lib:$$ORIGIN/mlx/lib' -lmlx -pthread -o $@

$(OUT)/libmlx-agx.so: $(SRCS_BRIDGE_CORE) $(HEADERS_MLX) $(AGX_RUNTIME)/build/$(TARGET)/libagx-runtime.a
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_HW) -fPIC -shared $(SRCS_BRIDGE_CORE) \
		$(AGX_RUNTIME)/build/$(TARGET)/libagx-runtime.a -pthread -o $@

# Verify ELF RPATH/RUNPATH hygiene (no absolute/private home paths, $ORIGIN on
# libmlx.so when vendoring libopenblas) and clean-HOME load with LD_LIBRARY_PATH unset.
LIBMLX_SO ?= $(MLX_DIR)/lib/libmlx.so
MLX_PKG_DIR ?= $(patsubst %/,%,$(dir $(MLX_DIR)))
check-rpath:
	@args=""; \
	 if [ -f "$(LIBMLX_SO)" ]; then args="$$args --libmlx $(LIBMLX_SO)"; fi; \
	 if [ -f "$(OUT)/libmlx-agx.so" ]; then args="$$args --libmlx-agx $(OUT)/libmlx-agx.so"; \
	 elif [ -f "$(OUT)/libmlx-agx-mock.so" ]; then args="$$args --libmlx-agx $(OUT)/libmlx-agx-mock.so"; fi; \
	 if [ -f "$(OUT)/_mlx_agx_group$(PY_EXT)" ]; then args="$$args --group $(OUT)/_mlx_agx_group$(PY_EXT)"; fi; \
	 if [ -d "$(MLX_PKG_DIR)/mlx" ]; then args="$$args --mlx-pkg-dir $(MLX_PKG_DIR)"; fi; \
	 $(PYTHON) overlay/check_rpath.py $$args --load-test --python "$(PYTHON)"

# Standalone real-M1-Pro GPU correctness + Vulkan/DRM DMA-BUF probe.
probe-m1pro: $(OUT)/probe_m1pro_agx

$(OUT)/probe_m1pro_agx: mlx/probe_m1pro_agx.cpp mlx/agx_device.cpp mlx/agx_chip_config.cpp $(HEADERS_MLX) $(AGX_RUNTIME)/build/$(TARGET)/libagx-runtime.a
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_HW) mlx/probe_m1pro_agx.cpp mlx/agx_device.cpp mlx/agx_chip_config.cpp \
		$(AGX_RUNTIME)/build/$(TARGET)/libagx-runtime.a -ldl -pthread -o $@

$(OUT)/test_mlx_agx: $(SRCS_CXX) $(HEADERS_MLX) $(OUT)/runtime-$(TARGET).o
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_BASE) -DMLX_AGX_MOCK_DRIVER=1 -I$(AGX_RUNTIME)/src $(SRCS_CXX) $(OUT)/runtime-$(TARGET).o $(MLX_LINK) -o $@

$(OUT)/test_bridge: mlx/test_bridge.cpp mlx/mock_xdma_peer.cpp overlay/agx_bridge_hook.h $(SRCS_BRIDGE_MOCK) $(HEADERS_MLX) $(OUT)/runtime-$(TARGET).o
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_BASE) -DMLX_AGX_MOCK_DRIVER=1 -I$(AGX_RUNTIME)/src \
		mlx/test_bridge.cpp mlx/mock_xdma_peer.cpp $(SRCS_BRIDGE_MOCK) $(OUT)/runtime-$(TARGET).o $(MLX_LINK) -ldl -Wl,--wrap=pthread_mutex_trylock -o $@

test-overlay:
	@if [ -z "$(OMARCHY_MLX_DIR)" ]; then \
	  echo "ERROR: OMARCHY_MLX_DIR not set and no sibling omarchy-mlx checkout found" >&2; exit 2; \
	fi
	@if [ -z "$(VULKAN_INC)" ]; then \
	  echo "ERROR: VULKAN_INC not set and /usr/include/vulkan/vulkan.h not found" >&2; exit 2; \
	fi
	$(PYTHON) overlay/check_overlay_compile.py \
	  --mlx-agx-dir . \
	  --omarchy-dir "$(OMARCHY_MLX_DIR)" \
	  --mlx-include "$(OMARCHY_MLX_HEADERS)" \
	  --vulkan-include "$(VULKAN_INC)" \
	  --out-dir "$(OUT)/overlay-check" \
	  --cxx "$(CXX)"

$(OUT)/test_pin_oom: mlx/test_pin_oom.cpp overlay/agx_bridge_hook.h $(SRCS_BRIDGE_MOCK) $(HEADERS_MLX) $(OUT)/runtime-$(TARGET).o
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_BASE) -DMLX_AGX_MOCK_DRIVER=1 -I$(AGX_RUNTIME)/src \
		mlx/test_pin_oom.cpp $(SRCS_BRIDGE_MOCK) $(OUT)/runtime-$(TARGET).o $(MLX_LINK) -o $@

test: $(PACK) $(OUT)/test_mlx_agx $(OUT)/test_bridge $(OUT)/test_pin_oom $(OUT)/libmlx-agx-mock.so
	$(OUT)/test_mlx_agx $(PACK)
	$(OUT)/test_bridge $(PACK) $(OUT)/libmlx-agx-mock.so
	$(OUT)/test_pin_oom $(PACK)
	PYTHONPATH=bench $(PYTHON) -B -m unittest discover -s bench -p 'test_*.py' -v
	@if [ -n "$(OMARCHY_MLX_DIR)" ] && [ -n "$(VULKAN_INC)" ]; then \
	  $(MAKE) test-overlay OMARCHY_MLX_DIR="$(OMARCHY_MLX_DIR)" OMARCHY_MLX_HEADERS="$(OMARCHY_MLX_HEADERS)" VULKAN_INC="$(VULKAN_INC)" PYTHON="$(PYTHON)" CXX="$(CXX)" OUT="$(OUT)"; \
	else \
	  echo "NOTE: skipping test-overlay (set OMARCHY_MLX_DIR and VULKAN_INC to compile-check patched overlay files)"; \
	fi

$(OUT)/test_mlx_agx_asan: $(SRCS_CXX) $(HEADERS_MLX) $(OUT)/runtime-$(TARGET)-asan.o
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_BASE) -DMLX_AGX_MOCK_DRIVER=1 -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		-I$(AGX_RUNTIME)/src $(SRCS_CXX) $(OUT)/runtime-$(TARGET)-asan.o $(MLX_LINK) -o $@

$(OUT)/test_bridge_asan: mlx/test_bridge.cpp mlx/mock_xdma_peer.cpp overlay/agx_bridge_hook.h $(SRCS_BRIDGE_MOCK) $(HEADERS_MLX) $(OUT)/runtime-$(TARGET)-asan.o
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_BASE) -DMLX_AGX_MOCK_DRIVER=1 -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		-I$(AGX_RUNTIME)/src mlx/test_bridge.cpp mlx/mock_xdma_peer.cpp $(SRCS_BRIDGE_MOCK) $(OUT)/runtime-$(TARGET)-asan.o $(MLX_LINK) -ldl -Wl,--wrap=pthread_mutex_trylock -o $@

test-asan: $(PACK) $(OUT)/test_mlx_agx_asan $(OUT)/test_bridge_asan $(OUT)/libmlx-agx-mock.so
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(OUT)/test_mlx_agx_asan $(PACK)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(OUT)/test_bridge_asan $(PACK) $(OUT)/libmlx-agx-mock.so
	@if [ -n "$(OMARCHY_MLX_DIR)" ] && [ -n "$(VULKAN_INC)" ]; then \
	  $(PYTHON) overlay/check_overlay_compile.py --mlx-agx-dir . --omarchy-dir "$(OMARCHY_MLX_DIR)" --mlx-include "$(OMARCHY_MLX_HEADERS)" --vulkan-include "$(VULKAN_INC)" --out-dir "$(OUT)/overlay-check-asan" --cxx "$(CXX)" --sanitizers asan; \
	fi

$(OUT)/test_comm_tsan: mlx/test_comm_tsan.cpp mlx/mock_xdma_peer.cpp $(SRCS_BRIDGE_MOCK) $(HEADERS_MLX) $(OUT)/runtime-$(TARGET)-tsan.o
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS_BASE) -DMLX_AGX_MOCK_DRIVER=1 -g -O1 -fsanitize=thread -fno-omit-frame-pointer \
		-I$(AGX_RUNTIME)/src mlx/test_comm_tsan.cpp mlx/mock_xdma_peer.cpp $(SRCS_BRIDGE_MOCK) $(OUT)/runtime-$(TARGET)-tsan.o -pthread -o $@

test-tsan: $(PACK) $(OUT)/test_comm_tsan
	TSAN_OPTIONS=halt_on_error=1 $(OUT)/test_comm_tsan $(PACK)
	@if [ -n "$(OMARCHY_MLX_DIR)" ] && [ -n "$(VULKAN_INC)" ]; then \
	  $(PYTHON) overlay/check_overlay_compile.py --mlx-agx-dir . --omarchy-dir "$(OMARCHY_MLX_DIR)" --mlx-include "$(OMARCHY_MLX_HEADERS)" --vulkan-include "$(VULKAN_INC)" --out-dir "$(OUT)/overlay-check-tsan" --cxx "$(CXX)" --sanitizers tsan; \
	fi

clean:
	rm -rf $(OUT)
