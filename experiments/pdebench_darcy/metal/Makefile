CXX := clang++
CXXFLAGS := -std=c++17 -O3 -dynamiclib -fPIC -fobjc-arc -ffp-contract=off -Wall -Wextra -Werror
LIB := libdrwalk_darcy2d.dylib
EMBEDDED := .build/embedded_msl.h

.PHONY: all clean
all: $(LIB)

$(EMBEDDED): darcy2d_engine.h darcy2d_kernels.metal Makefile
	mkdir -p .build
	{ printf '%s\n' 'static const char embedded_msl[] = R"DARCY_MSL('; cat darcy2d_engine.h darcy2d_kernels.metal; printf '%s\n' ')DARCY_MSL";'; } > $@.tmp
	mv $@.tmp $@

$(LIB): darcy2d_engine.mm $(EMBEDDED)
	$(CXX) $(CXXFLAGS) -I.build -framework Metal -framework Foundation darcy2d_engine.mm -o $@

clean:
	rm -rf .build $(LIB)
