CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fPIC -fobjc-arc -ffp-contract=off -Wall -Wextra -Werror
LIB := libspot_dirichlet_metal.dylib
EMBEDDED := .build/embedded_dirichlet_msl.h

.PHONY: all clean
all: $(LIB)

$(EMBEDDED): spot_dirichlet_engine.h spot_dirichlet_kernels.metal Makefile
	mkdir -p .build/tmp
	{ printf '%s\n' 'static const char embedded_dirichlet_msl[] = R"SD_MSL('; cat spot_dirichlet_engine.h spot_dirichlet_kernels.metal; printf '%s\n' ')SD_MSL";'; } > $@.tmp
	mv $@.tmp $@

$(LIB): spot_dirichlet_engine.mm $(EMBEDDED)
	mkdir -p .build/tmp
	TMPDIR="$(CURDIR)/.build/tmp" $(CXX) $(CXXFLAGS) -dynamiclib -Wl,-install_name,@rpath/$(LIB) \
		-I.build -framework Foundation -framework Metal spot_dirichlet_engine.mm -o $@.tmp
	mv $@.tmp $@

clean:
	rm -rf .build $(LIB) $(LIB).tmp
