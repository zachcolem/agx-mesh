AGX_RUNTIME ?= $(abspath ../agx-runtime)
UAPI ?= $(AGX_RUNTIME)/build/uapi

.PHONY: compiler test bench_mmr bench_attn_batch bench_dequant_gemm
compiler:
	./generate.sh compiler

# build/bench_mmr PACK checks and times the mmr_* kernels on an M1-family GPU; with --emulate it
# checks itself on any machine (ggml/bench_mmr.cpp). Needs the g13s runtime archive.
bench_mmr:
	mkdir -p build
	c++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -DBA_G13 -I"$(AGX_RUNTIME)/include" \
		ggml/bench_mmr.cpp "$(AGX_RUNTIME)/build/g13s/libagx-runtime.a" -pthread -o build/bench_mmr

# build/bench_attn_batch PACK checks and times attn128_batch* against baseline attn128 on G13S;
# --dry-run and --emulate work offline without a GPU. Needs the g13s runtime archive.
bench_attn_batch:
	mkdir -p build
	c++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -DBA_G13 -I"$(AGX_RUNTIME)/include" \
		ggml/bench_attn_batch.cpp "$(AGX_RUNTIME)/build/g13s/libagx-runtime.a" -pthread -o build/bench_attn_batch

# build/bench_dequant_gemm PACK checks and times the dqg_* kernels (GGML_AGX_DEQUANT_GEMM) beside the
# mmr_* kernels on an M1-family GPU, and says of every product whether GGML_AGX_DEQUANT_GEMM=1 takes
# it; with --emulate it checks itself on any machine (ggml/bench_dequant_gemm.cpp). Needs the g13s
# runtime archive and a pack built with GGML_AGX_FAST_PREFILL=1 GGML_AGX_DEQUANT_GEMM=1.
bench_dequant_gemm:
	mkdir -p build
	c++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -DBA_G13 -I"$(AGX_RUNTIME)/include" \
		ggml/bench_dequant_gemm.cpp "$(AGX_RUNTIME)/build/g13s/libagx-runtime.a" -pthread \
		-o build/bench_dequant_gemm

test:
	./ggml/test_comm_direct.sh "$(LLAMA)" plain
	./ggml/test_backend.sh "$(LLAMA)"
	@set -e; for target in g13s g14x g15s g16s; do \
		./ggml/test_chain_backend.sh "$(LLAMA)" "$(LLAMA_BUILD)" "$(UAPI)" $$target; \
	done
	./ggml/test_comm_stack.sh "$(LLAMA)" plain
	@set -e; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	for target in BA_G13 BA_G14X BA_G15S BA_G16; do \
		c++ -D$$target -std=c++17 -O2 -Wall -Wextra -Werror -I"$(AGX_RUNTIME)/include" \
			ggml/test_self_check.cpp -o "$$tmp/test-sc-$$target"; \
		"$$tmp/test-sc-$$target"; \
	done; \
	flags="-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off"; \
	c++ $$flags ggml/test_mmr.cpp -o "$$tmp/test-mmr"; \
	"$$tmp/test-mmr"; \
	c++ $$flags -DBA_G13 -ffunction-sections -Wl,--gc-sections -isystem "$(LLAMA)/ggml/include" \
		-isystem "$(LLAMA)/ggml/src" -I"$(AGX_RUNTIME)/include" ggml/test_mmr_dispatch.cpp \
		-L"$(LLAMA_BUILD)/bin" -lggml-base -o "$$tmp/test-mmr-dispatch"; \
	for setting in "" 1 mm all=q4k 1,c8,noswap 1,min=5,swap 1,gu fixed mm,fixed fixed,split \
			mm,fixed,half,c8,swap fixed,gu q4k=8x16,q8=16x16,q40=32x8 mm,q4k=32x8,gu=8x16,swap; do \
		echo "== test_mmr_dispatch GGML_AGX_FAST_PREFILL=$$setting"; \
		GGML_AGX_FAST_PREFILL=$$setting LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" "$$tmp/test-mmr-dispatch"; \
	done; \
	echo "== test_mmr_dispatch GGML_AGX_FAST_PREFILL=1,gu --other-chip"; \
	GGML_AGX_FAST_PREFILL=1,gu LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" "$$tmp/test-mmr-dispatch" --other-chip; \
	for setting in 1 1,gu fixed,gu q4k=8x16,q8=16x16,q40=32x8 mm,q4k=32x8,gu=8x16,swap; do \
		echo "== test_mmr_dispatch GGML_AGX_DFLASH_TURBO=1 GGML_AGX_FAST_PREFILL=$$setting"; \
		GGML_AGX_DFLASH_TURBO=1 GGML_AGX_FAST_PREFILL=$$setting LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" \
			"$$tmp/test-mmr-dispatch"; \
	done; \
	for dqg in 1 all; do \
		for turbo in 0 1; do \
			for setting in 1 1,gu; do \
				echo "== test_mmr_dispatch GGML_AGX_DEQUANT_GEMM=$$dqg GGML_AGX_DFLASH_TURBO=$$turbo" \
					"GGML_AGX_FAST_PREFILL=$$setting"; \
				GGML_AGX_DEQUANT_GEMM=$$dqg GGML_AGX_DFLASH_TURBO=$$turbo GGML_AGX_FAST_PREFILL=$$setting \
					LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" "$$tmp/test-mmr-dispatch"; \
			done; \
		done; \
	done; \
	echo "== test_mmr_dispatch GGML_AGX_DEQUANT_GEMM=all GGML_AGX_DFLASH_TURBO=1 GGML_AGX_FAST_PREFILL=1,gu --other-chip"; \
	GGML_AGX_DEQUANT_GEMM=all GGML_AGX_DFLASH_TURBO=1 GGML_AGX_FAST_PREFILL=1,gu LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" \
		"$$tmp/test-mmr-dispatch" --other-chip; \
	c++ $$flags -DBA_G13 -ffunction-sections -Wl,--gc-sections -isystem "$(LLAMA)/ggml/include" \
		-isystem "$(LLAMA)/ggml/src" -I"$(AGX_RUNTIME)/include" ggml/test_dflash_turbo.cpp \
		-L"$(LLAMA_BUILD)/bin" -lggml-base -lggml-cpu -lm -lpthread -o "$$tmp/test-dflash-turbo"; \
	for setting in 0 1 "1 --other-chip"; do \
		set -- $$setting; \
		echo "== test_dflash_turbo GGML_AGX_DFLASH_TURBO=$$setting"; \
		GGML_AGX_DFLASH_TURBO=$$1 LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" "$$tmp/test-dflash-turbo" $$2; \
	done; \
	c++ $$flags -DBA_G13 -ffunction-sections -Wl,--gc-sections -isystem "$(LLAMA)/ggml/include" \
		-isystem "$(LLAMA)/ggml/src" -I"$(AGX_RUNTIME)/include" ggml/test_q36_turbo.cpp \
		-L"$(LLAMA_BUILD)/bin" -lggml-base -lm -lpthread -o "$$tmp/test-q36-turbo"; \
	for setting in 0 1 "1 --other-chip"; do \
		set -- $$setting; \
		echo "== test_q36_turbo GGML_AGX_Q36_TURBO=$$setting"; \
		GGML_AGX_Q36_TURBO=$$1 LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" "$$tmp/test-q36-turbo" $$2; \
	done; \
	c++ $$flags ggml/test_attn_batch.cpp -o "$$tmp/test-attn-batch"; \
	"$$tmp/test-attn-batch"; \
	c++ $$flags -DBA_G13 -ffunction-sections -Wl,--gc-sections -isystem "$(LLAMA)/ggml/include" \
		-isystem "$(LLAMA)/ggml/src" -I"$(AGX_RUNTIME)/include" ggml/test_attn_batch_dispatch.cpp \
		-L"$(LLAMA_BUILD)/bin" -lggml-base -o "$$tmp/test-attn-batch-dispatch"; \
	for setting in "" 0 1 bn8 nosplit split 1,min=4; do \
		echo "== test_attn_batch_dispatch GGML_AGX_ATTN_BATCH=$$setting"; \
		GGML_AGX_ATTN_BATCH=$$setting LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" "$$tmp/test-attn-batch-dispatch"; \
	done; \
	echo "== test_attn_batch_dispatch GGML_AGX_ATTN_BATCH=1 --other-chip"; \
	GGML_AGX_ATTN_BATCH=1 LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" "$$tmp/test-attn-batch-dispatch" --other-chip; \
	c++ $$flags ggml/test_dqg.cpp -o "$$tmp/test-dqg"; \
	"$$tmp/test-dqg"; \
	c++ $$flags -DBA_G13 -ffunction-sections -Wl,--gc-sections -isystem "$(LLAMA)/ggml/include" \
		-isystem "$(LLAMA)/ggml/src" -I"$(AGX_RUNTIME)/include" ggml/test_dqg_dispatch.cpp \
		-L"$(LLAMA_BUILD)/bin" -lggml-base -o "$$tmp/test-dqg-dispatch"; \
	for setting in "" 1 auto slab 1,min=128 all all,tile=32x16 all,slab,kslab=2 all,mb=2,chunk=64 \
			all,slab,x32,kslab=2,noswap 1,bogus; do \
		for prefill in "" 1,gu; do \
			echo "== test_dqg_dispatch GGML_AGX_DEQUANT_GEMM=$$setting GGML_AGX_FAST_PREFILL=$$prefill"; \
			GGML_AGX_DEQUANT_GEMM=$$setting GGML_AGX_FAST_PREFILL=$$prefill \
				LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" "$$tmp/test-dqg-dispatch"; \
		done; \
	done; \
	for setting in 1 all; do \
		echo "== test_dqg_dispatch GGML_AGX_DEQUANT_GEMM=$$setting GGML_AGX_FAST_PREFILL=1,gu --other-chip"; \
		GGML_AGX_DEQUANT_GEMM=$$setting GGML_AGX_FAST_PREFILL=1,gu LD_LIBRARY_PATH="$(LLAMA_BUILD)/bin" \
			"$$tmp/test-dqg-dispatch" --other-chip; \
	done

# build/bench_one_submit times the GPU-direct link's submission modes between two machines, without a
# model (ggml/bench_one_submit.cpp). Needs LLAMA and LLAMA_BUILD.
.PHONY: bench_one_submit
bench_one_submit:
	@mkdir -p build
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror -isystem "$(LLAMA)/ggml/include" ggml/bench_one_submit.cpp \
		-L"$(LLAMA_BUILD)/bin" -lggml -lggml-base -pthread -o build/bench_one_submit

# Optional G13S A/B benchmark of the GGML_AGX_SOLO3 kernels. Build the runtime first.
.PHONY: bench_solo3
bench_solo3:
	@mkdir -p build
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror -DBA_G13 -I"$(AGX_RUNTIME)/include" \
		ggml/bench_solo3.cpp "$(AGX_RUNTIME)/build/g13s/libagx-runtime.a" -o build/bench_solo3
