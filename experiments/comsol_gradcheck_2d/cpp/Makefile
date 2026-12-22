CXX := clang++
CXXFLAGS := -O3 -std=c++17 -pthread -fPIC -dynamiclib -Wall -Wextra

LIBS := libwost2d.dylib libwost2d_blind.dylib

.PHONY: all clean
all: $(LIBS)

libwost2d.dylib: wost2d_robin.cpp Makefile
	$(CXX) $(CXXFLAGS) $< -o $@

libwost2d_blind.dylib: wost2d_robin_blind.cpp Makefile
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(LIBS)
