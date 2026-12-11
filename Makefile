# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 / gfx906 HIP / Blackhole P150A C++20 TT-Metalium Build System
# Models: google/medgemma-2-26b-a4b-it (30L MoE 128x8, H=2816, D=256/512) & google/medgemma-2-e4b-it (42L Dense+PLE, H=2560, D=256/512)
# Zero Python anywhere in bare-metal repository.

CXX      ?= g++
HIPCC    ?= /opt/rocm/bin/hipcc
GCC_DIR  ?= /usr/lib/gcc/x86_64-linux-gnu/11

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS := -std=c++17 -O3 -march=native -fopenmp -pthread -Wall -Wextra -Werror $(PREFIX_MAP)
HIPFLAGS := --gcc-install-dir=$(GCC_DIR) -fPIC -std=c++17 -O3 --offload-arch=gfx906 -fno-gpu-rdc \
            -Wall -Wextra -Werror -Wno-unused-command-line-argument $(PREFIX_MAP)

ROCM_INC := -I/opt/rocm/include -Isrc -Imi50 -Ip150
ROCM_LIB := -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -lz -ldl -fopenmp -pthread -lrt

BUILD := build
BIN   := bin

CORE_OBJS := $(BUILD)/mg_tokenizer.o \
             $(BUILD)/mg_kernels.o \
             $(BUILD)/mg_vit.o \
             $(BUILD)/mg_mi50_runtime.o

HEADERS := src/mg_config.hpp src/mg_host_allreduce.hpp src/mg_json.hpp src/mg_safetensors.hpp \
           src/mg_safetensors_writer.hpp src/mg_hlut4_pack.hpp \
           src/mg_tokenizer.hpp src/mg_live_progress.hpp src/mg_sse_keepalive.hpp \
           src/mg_chat_prefix_cache.hpp src/mg_p150_client.hpp \
           mi50/mg_kernels.hpp mi50/mg_vit.hpp \
           mi50/mg_kvblk_cache.hpp mi50/mg_mi50_runtime.hpp p150/mg_p150_shm.hpp

.PHONY: all p150 audit-gfx906 clean

all: $(BIN)/medgemma2_fe \
     $(BIN)/medgemma_pack_hlut4 \
     $(BIN)/medgemma_kld_parity \
     $(BIN)/mg_sanitize_verifier \
     $(BIN)/mg_sanitize_session \
     $(BIN)/mg_session_to_md \
     $(BIN)/mg_sse_keepalive_test \
     $(BIN)/mg_host_allreduce_test \
     $(BIN)/mg_sliding_ring_test

$(BUILD) $(BIN):
	@mkdir -p $(BUILD) $(BIN)

$(BUILD)/mg_tokenizer.o: src/mg_tokenizer.cpp src/mg_tokenizer.hpp src/mg_json.hpp src/mg_config.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

$(BUILD)/mg_kernels.o: mi50/mg_kernels.hip mi50/mg_kernels.hpp src/mg_host_allreduce.hpp src/mg_config.hpp | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -c $< -o $@

$(BUILD)/mg_vit.o: mi50/mg_vit.cpp mi50/mg_vit.hpp src/mg_config.hpp src/mg_safetensors.hpp src/mg_json.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) -c $< -o $@

$(BUILD)/mg_mi50_runtime.o: mi50/mg_mi50_runtime.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) -c $< -o $@

$(BIN)/medgemma2_fe: mi50/mg_fe.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@
	ln -sf medgemma2_fe $(BIN)/medgemma_fe

$(BIN)/medgemma_pack_hlut4: tools/medgemma_pack_hlut4.cpp src/mg_config.hpp src/mg_hlut4_pack.hpp src/mg_json.hpp src/mg_safetensors.hpp src/mg_safetensors_writer.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/medgemma_kld_parity: tools/medgemma_kld_parity.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/mg_sanitize_verifier: tools/mg_sanitize_verifier.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/mg_sanitize_session: tools/mg_sanitize_session.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/mg_session_to_md: tools/mg_session_to_md.cpp src/mg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/mg_sse_keepalive_test: tools/mg_sse_keepalive_test.cpp $(BUILD)/mg_tokenizer.o src/mg_sse_keepalive.hpp src/mg_live_progress.hpp src/mg_json.hpp src/mg_tokenizer.hpp src/mg_config.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(BUILD)/mg_tokenizer.o -o $@

$(BIN)/mg_host_allreduce_test: tools/mg_host_allreduce_test.cpp src/mg_host_allreduce.hpp src/mg_config.hpp src/mg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/mg_sliding_ring_test: tools/mg_sliding_ring_test.cpp $(BUILD)/mg_kernels.o $(BUILD)/mg_tokenizer.o $(BUILD)/mg_vit.o $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(BUILD)/mg_kernels.o $(BUILD)/mg_tokenizer.o $(BUILD)/mg_vit.o $(ROCM_LIB) -o $@

p150:
	bash p150/build.sh p150_medgemma2_worker
	rm -f p150/p150_medgemma_worker

audit-gfx906: | $(BUILD)
	@echo "[audit-gfx906] Dumping gfx906 ISA for mi50/mg_kernels.hip..."
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -S --cuda-device-only mi50/mg_kernels.hip -o $(BUILD)/mg_kernels_gfx906.s
	@KCNT=$$(grep -c 'amdhsa_private_segment_fixed_size' $(BUILD)/mg_kernels_gfx906.s); \
	 NZ=$$(grep 'amdhsa_private_segment_fixed_size' $(BUILD)/mg_kernels_gfx906.s | grep -vc ' 0$$' || true); \
	 TRIG=$$(grep -Ec 'v_sin_f32|v_cos_f32' $(BUILD)/mg_kernels_gfx906.s || true); \
	 SLC=$$(grep -Ec '\bslc\b' $(BUILD)/mg_kernels_gfx906.s || true); \
	 SPILL=$$(grep -Ec 'scratch_load|scratch_store|s_mov_b32 flat_scratch' $(BUILD)/mg_kernels_gfx906.s || true); \
	 FDOT2=$$(grep -c 'v_dot2_f32_f16' $(BUILD)/mg_kernels_gfx906.s || true); \
	 PYCNT=$$(find src mi50 p150 tools scripts -maxdepth 4 -name '*.py' 2>/dev/null | wc -l); \
	 echo "[audit-gfx906] kernels=$$KCNT nonzero_scratch=$$NZ spills=$$SPILL hw_trig=$$TRIG slc=$$SLC fdot2=$$FDOT2 py_files=$$PYCNT"; \
	 test "$$NZ" -eq 0 && test "$$TRIG" -eq 0 && test "$$SLC" -eq 0 && test "$$SPILL" -eq 0 && test "$$FDOT2" -gt 0 && test "$$PYCNT" -eq 0
	@echo "[audit-gfx906] PASS (100% zero-scratch, 0 spills, 0 trig, 0 slc, v_dot2_f32_f16 active, 0 .py files)"

clean:
	rm -rf $(BUILD)/*.o $(BUILD)/*.s $(BIN)/* p150/p150_medgemma_worker p150/p150_medgemma2_worker

# ============================================================================
# Unified ISO/IEC 27001:2022, ISO/IEC 42001:2023, IEC 62304 4-SOUP,
# Hash-Only NIST FIPS 205 (SLH-DSA), Kolmogorov-Cramer-Dumitrescu &
# Stage-14 California Statutory + 22-Standard ISO/FDA/NIST Conformity Gate
# ============================================================================
ISO_CXX      ?= g++
ISO_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -ffile-prefix-map="$(CURDIR)"=.
ISO_PACK_DIR := iso-audit-pack
ISO_REC_DIR  := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR  := $(ISO_PACK_DIR)/artifacts
DAEMON_ELFS  ?= --elf bin/iso_evidence_verifier --elf bin/kolmogorov_dumitrescu_metrology_verifier --elf bin/iso_conformance_pdf --elf bin/california_statutory_verifier

.PHONY: iso-tools california-audit iso-evidence iso-clean

bin/california_statutory_verifier: tools/california_statutory_verifier.cpp
	@mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/california_statutory_verifier.cpp -o bin/california_statutory_verifier

iso-tools: bin/california_statutory_verifier
	@mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_svg_plates.cpp -o bin/iso_svg_plates

california-audit: bin/california_statutory_verifier
	@mkdir -p $(ISO_REC_DIR)
	./bin/california_statutory_verifier \
		--doc $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--iso-receipt $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--json $(ISO_REC_DIR)/california_statutory_conformity_receipt.json

iso-evidence: iso-tools
	@BIND_ARG=""; \
	if [ -f "$(ISO_REC_DIR)/locked_silicon_binding.json" ]; then \
		BIND_ARG="--binding-file $(ISO_REC_DIR)/locked_silicon_binding.json"; \
	fi; \
	./bin/kolmogorov_dumitrescu_metrology_verifier --self-test $$BIND_ARG \
		--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_svg_plates --out-dir $(ISO_ART_DIR)
	@for svg in $(ISO_ART_DIR)/*.svg; do \
		[ -f "$$svg" ] || continue; \
		./bin/california_statutory_verifier \
			--stamp-sb942-svg "$$svg" \
			--system "bespoke-ontology-iso-plate" \
			--version "v1.0.3-iso-california" \
			--timestamp "2026-12-09T00:00:00Z"; \
		./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
	done
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	$(MAKE) california-audit
	@EXTRA_HASH=""; \
	for f in \
		$(ISO_REC_DIR)/locked_silicon_binding.json \
		$(ISO_REC_DIR)/production_daemon_elf_audit_receipt.json \
		$(ISO_REC_DIR)/production_daemon_cyclonedx_1_5_sbom.json \
		$(ISO_ART_DIR)/plate_iso_01_zero_egress_boundary.svg \
		$(ISO_ART_DIR)/plate_iso_02_dumitrescu_kolmogorov.svg; do \
		if [ -f "$$f" ]; then EXTRA_HASH="$$EXTRA_HASH --hash-file $$f"; fi; \
	done; \
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json \
		--hash-file $(ISO_REC_DIR)/california_statutory_conformity_receipt.json \
		--hash-file $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf \
		--hash-file $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--hash-file GEMINI.md \
		--hash-file NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md \
		$$EXTRA_HASH \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	@TMPCHK=$$(mktemp -d); \
	cp -f $(ISO_REC_DIR)/* "$$TMPCHK/"; \
	cp -f $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf "$$TMPCHK/"; \
	for svg in $(ISO_ART_DIR)/*.svg; do [ -f "$$svg" ] && cp -f "$$svg" "$$TMPCHK/"; done; \
	cp -f $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
	      $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
	      $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
	      tools/california_statutory_verifier.cpp \
	      GEMINI.md \
	      NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md "$$TMPCHK/"; \
	for tok in $(DAEMON_ELFS); do [ "$$tok" = "--elf" ] && continue; [ -f "$$tok" ] && cp -f "$$tok" "$$TMPCHK/"; done; \
	(cd "$$TMPCHK" && sha512sum -c SHA512SUMS.txt); \
	rm -rf "$$TMPCHK"
	./bin/iso_evidence_verifier --verify-slhdsa $(ISO_REC_DIR)/SHA512SUMS.txt $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa

iso-clean:
	rm -f bin/iso_evidence_verifier bin/kolmogorov_dumitrescu_metrology_verifier bin/iso_conformance_pdf bin/iso_svg_plates bin/california_statutory_verifier
