CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fPIC -fobjc-arc -ffp-contract=off -Wall -Wextra -Werror
LIB := librobin3d_metal.dylib
EMBEDDED := .build/embedded_msl.h

.PHONY: all clean
all: $(LIB)

$(EMBEDDED): robin3d_engine.h robin3d_kernels.metal Makefile
	mkdir -p .build/tmp
	{ printf '%s\n' 'static const char embedded_msl[] = R"ROBIN3D_MSL('; cat robin3d_engine.h robin3d_kernels.metal; printf '%s\n' ')ROBIN3D_MSL";'; } > $@.tmp
	mv $@.tmp $@

$(LIB): robin3d_engine.mm $(EMBEDDED)
	mkdir -p .build/tmp
	TMPDIR="$(CURDIR)/.build/tmp" $(CXX) $(CXXFLAGS) -dynamiclib -Wl,-install_name,@rpath/$(LIB) \
		-I.build -framework Foundation -framework Metal robin3d_engine.mm -o $@.tmp
	mv $@.tmp $@

clean:
	rm -rf .build $(LIB) $(LIB).tmp
