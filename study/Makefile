# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 Station U4/U5 & Stage 3 Study Driver, Zero-PII Scrubber & 4-Page PDF Suite
# Zero Python anywhere. Strict -Wall -Wextra -Werror + ELF prefix-map hygiene.

CXX      ?= g++
PREFIX   := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS := -std=c++17 -O3 -msse4.2 -Wall -Wextra -Werror $(PREFIX)
LDFLAGS  := -pthread -ldl -lz

BUILD    := build
BIN      := bin

BINS := $(BIN)/gate_gui_uveitis_cutover \
        $(BIN)/medgemma2_sram_and_hlut4 \
        $(BIN)/uveitis_study_driver \
        $(BIN)/uveitis_pdf_builder \
        $(BIN)/uveitis_triad_pdf_monograph \
        $(BIN)/uveitis_svg_plate_tool

HEADERS := src/study_json.hpp src/study_sanitize.hpp

.PHONY: all clean audit

all: $(BINS)

$(BUILD) $(BIN):
	@mkdir -p $(BUILD) $(BIN)

$(BIN)/gate_gui_uveitis_cutover: tools/gate_gui_uveitis_cutover.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(LDFLAGS) -o $@

$(BIN)/medgemma2_sram_and_hlut4: tools/medgemma2_sram_and_hlut4.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN)/uveitis_study_driver: tools/uveitis_study_driver.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(LDFLAGS) -o $@

$(BIN)/uveitis_pdf_builder: tools/uveitis_pdf_builder.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(LDFLAGS) -o $@

$(BIN)/uveitis_triad_pdf_monograph: tools/uveitis_triad_pdf_monograph.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(LDFLAGS) -o $@

$(BIN)/uveitis_svg_plate_tool: tools/uveitis_svg_plate_tool.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(LDFLAGS) -o $@

audit: all
	@echo "[audit] Checking zero .py files in study/..."
	@PYCNT=$$(find . -maxdepth 4 -name '*.py' 2>/dev/null | wc -l); \
	 echo "[audit] py_files=$$PYCNT"; \
	 test "$$PYCNT" -eq 0
	@echo "[audit] Checking zero ELF path leaks in bin/*..."
	@LEAK=$$(strings $(BIN)/* | grep -c '/''home/' || true); \
	 echo "[audit] elf_home_leaks=$$LEAK"; \
	 test "$$LEAK" -eq 0
	@echo "[audit] Checking SPDX Apache-2.0 headers + LICENSE/NOTICE/CITATION.cff + specs/..."
	@test -f LICENSE && grep -q 'Apache License, Version 2.0' LICENSE
	@test -f NOTICE && grep -q 'bespoke ontology' NOTICE && grep -q 'the kitchen' NOTICE
	@test -f CITATION.cff && grep -q 'license: Apache-2.0' CITATION.cff
	@test -f specs/uveitis_triad_svg_plates_spec.json
	@for f in src/*.hpp tools/*.cpp; do \
	   grep -q 'SPDX-License-Identifier: Apache-2.0' "$$f" || { echo "[FAIL] Missing SPDX in $$f"; exit 1; }; \
	 done
	@echo "[audit] Checking dynamic shared libraries..."
	@for b in $(BINS); do \
	   if ldd "$$b" | grep -q 'not found'; then echo "[FAIL] Missing shlib in $$b"; exit 1; fi; \
	 done
	@echo "[audit] Running offline --self-test / --help sanity gates..."
	@./$(BIN)/medgemma2_sram_and_hlut4 --self-test
	@./$(BIN)/gate_gui_uveitis_cutover --self-test
	@./$(BIN)/uveitis_study_driver --help >/dev/null
	@./$(BIN)/uveitis_study_driver --self-test
	@./$(BIN)/uveitis_pdf_builder --self-test
	@rm -f /tmp/study_selftest.pdf
	@./$(BIN)/uveitis_triad_pdf_monograph --self-test
	@pdfinfo /tmp/uveitis_triad_4page_monograph_selftest.pdf | grep -qE '^Pages:[[:space:]]+4$$'
	@pdfinfo /tmp/uveitis_triad_4page_monograph_selftest.pdf | grep -q '595\.28 x 841\.89 pts (A4)'
	@if pdfinfo /tmp/uveitis_triad_4page_monograph_selftest.pdf | grep -qE '^(Author|Creator|Producer|CreationDate|ModDate):[[:space:]]+[^[:space:]]'; then \
	   echo "[FAIL] Unexpected Info key in monograph PDF"; rm -f /tmp/uveitis_triad_4page_monograph_selftest.pdf; exit 1; \
	 fi
	@test "$$(pdftotext /tmp/uveitis_triad_4page_monograph_selftest.pdf - | grep -ci 'conversation://')" -eq 0
	@rm -f /tmp/uveitis_triad_4page_monograph_selftest.pdf
	@./$(BIN)/uveitis_svg_plate_tool --self-test --svg-spec specs/uveitis_triad_svg_plates_spec.json
	@echo "[audit] PASS (0 .py, 0 ELF path leaks, SPDX/Apache-2.0 OK, offline self-tests PASS)"

clean:
	rm -rf $(BUILD)/*.o $(BIN)/*
