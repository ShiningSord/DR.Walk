CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fPIC -fobjc-arc -ffp-contract=off -Wall -Wextra -Werror
LIB := libheatsink3d_metal.dylib
EMBEDDED := .build/embedded_msl.h

.PHONY: all clean
all: $(LIB)

$(EMBEDDED): heatsink_engine.h heatsink_kernels.metal Makefile
	mkdir -p .build/tmp
	{ printf '%s\n' 'static const char embedded_msl[] = R"HEATSINK3D_MSL('; cat heatsink_engine.h heatsink_kernels.metal; printf '%s\n' ')HEATSINK3D_MSL";'; } > $@.tmp
	mv $@.tmp $@

$(LIB): heatsink_engine.mm $(EMBEDDED)
	TMPDIR="$(CURDIR)/.build/tmp" $(CXX) $(CXXFLAGS) -dynamiclib -Wl,-install_name,@rpath/$(LIB) \
		-I.build -framework Foundation -framework Metal heatsink_engine.mm -o $@.tmp
	mv $@.tmp $@

clean:
	rm -rf .build $(LIB) $(LIB).tmp
