CXX := clang++
CXXFLAGS := -O3 -std=c++17 -shared -fPIC -pthread -Wall -Wextra -Werror
LIB := libtrack2_fish.dylib

.PHONY: all clean
all: $(LIB)

$(LIB): track2_engine.cpp Makefile
	$(CXX) $(CXXFLAGS) -Wl,-install_name,@rpath/$(LIB) track2_engine.cpp -o $@.tmp
	mv $@.tmp $@

clean:
	rm -f $(LIB) $(LIB).tmp
