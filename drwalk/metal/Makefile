CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fPIC -fobjc-arc -ffp-contract=off -Wall -Wextra -Werror
LIB := libicml3d_metal.dylib
REMESH_LIB := libmesh_remesh.dylib
EMBEDDED := .build/embedded_msl.h

.PHONY: all clean remesh
all: $(LIB) $(REMESH_LIB)
remesh: $(REMESH_LIB)

$(EMBEDDED): icml3d_engine.h icml3d_kernels.metal Makefile
	mkdir -p .build/tmp
	{ printf '%s\n' 'static const char embedded_msl[] = R"ICML3D_MSL('; cat icml3d_engine.h icml3d_kernels.metal; printf '%s\n' ')ICML3D_MSL";'; } > $@.tmp
	mv $@.tmp $@

$(LIB): icml3d_engine.mm $(EMBEDDED)
	mkdir -p .build/tmp
	TMPDIR="$(CURDIR)/.build/tmp" $(CXX) $(CXXFLAGS) -dynamiclib -Wl,-install_name,@rpath/$(LIB) \
		-I.build -framework Foundation -framework Metal icml3d_engine.mm -o $@.tmp
	mv $@.tmp $@

$(REMESH_LIB): mesh_remesh.cpp Makefile
	mkdir -p .build/tmp
	TMPDIR="$(CURDIR)/.build/tmp" $(CXX) -std=c++17 -O3 -fPIC -Wall -Wextra -Werror -dynamiclib -Wl,-install_name,@rpath/$(REMESH_LIB) \
		mesh_remesh.cpp -o $@.tmp
	mv $@.tmp $@

clean:
	rm -rf .build $(LIB) $(LIB).tmp $(REMESH_LIB) $(REMESH_LIB).tmp
