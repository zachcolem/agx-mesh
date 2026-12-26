.PHONY: compiler test
compiler:
	./generate.sh compiler

test:
	./ggml/test_comm_direct.sh "$(LLAMA)" plain
	./ggml/test_backend.sh "$(LLAMA)"
	@set -e; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	for target in BA_G13 BA_G14X BA_G15S BA_G16; do \
		c++ -D$$target -std=c++17 -O2 -Wall -Wextra -Werror -I"$(AGX_RUNTIME)/include" \
			ggml/test_self_check.cpp -o "$$tmp/test-sc-$$target"; \
		"$$tmp/test-sc-$$target"; \
	done

# Optional G13S A/B benchmark of the GGML_AGX_SOLO3 kernels. Build the runtime first.
AGX_RUNTIME ?= ../agx-runtime
.PHONY: bench_solo3
bench_solo3:
	@mkdir -p build
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror -DBA_G13 -I"$(AGX_RUNTIME)/include" \
		ggml/bench_solo3.cpp "$(AGX_RUNTIME)/build/g13s/libagx-runtime.a" -o build/bench_solo3
