CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fPIC -fobjc-arc -ffp-contract=off -Wall -Wextra -Werror
LIB := libsculpt3d_metal.dylib
EMBEDDED := .build/embedded_msl.h

.PHONY: all clean
all: $(LIB)

$(EMBEDDED): sculpt3d_engine.h sculpt3d_kernels.metal Makefile
	mkdir -p .build/tmp
	{ printf '%s\n' 'static const char embedded_msl[] = R"SCULPT3D_MSL('; cat sculpt3d_engine.h sculpt3d_kernels.metal; printf '%s\n' ')SCULPT3D_MSL";'; } > $@.tmp
	mv $@.tmp $@

$(LIB): sculpt3d_engine.mm $(EMBEDDED)
	mkdir -p .build/tmp
	TMPDIR="$(CURDIR)/.build/tmp" $(CXX) $(CXXFLAGS) -dynamiclib -Wl,-install_name,@rpath/$(LIB) \
		-I.build -framework Foundation -framework Metal sculpt3d_engine.mm -o $@.tmp
	mv $@.tmp $@

clean:
	rm -rf .build $(LIB) $(LIB).tmp
