CXX := xcrun clang++
CXXFLAGS := -std=c++17 -O3 -dynamiclib -fPIC -fobjc-arc -Wall -Wextra -Werror
BUILD := .build
TARGET := libdrwalk_eit2d.dylib

.PHONY: all clean
all: $(TARGET)

$(BUILD)/eit2d_embedded.h: eit2d_engine.h eit2d_kernels.metal
	@mkdir -p $(BUILD)
	@{ printf 'static constexpr char eit_msl[] = R"EITMSL(\n'; \
	  cat eit2d_engine.h; \
	  sed '/^#include "eit2d_engine.h"/d' eit2d_kernels.metal; \
	  printf '\n)EITMSL";\n'; } > $@.tmp
	@mv $@.tmp $@

$(TARGET): eit2d_engine.mm eit2d_engine.h $(BUILD)/eit2d_embedded.h
	$(CXX) $(CXXFLAGS) -I$(BUILD) eit2d_engine.mm -framework Metal -framework Foundation -o $(BUILD)/$@
	mv $(BUILD)/$@ $@

clean:
	rm -rf $(BUILD) $(TARGET)
