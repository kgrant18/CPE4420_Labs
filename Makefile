CXX = g++
CXXFLAGS = -O3 -pthread -Wall -Wextra $(shell pkg-config --cflags opencv4)
LIBS = -pthread $(shell pkg-config --libs opencv4)

all: original sobel_optimized

original: sobel_original.o
	$(CXX) -o $@ $^ $(LIBS)

sobel_optimized: streamingSobel.o
	$(CXX) -o $@ $^ $(LIBS)

%.o: %.cpp sobel_filter.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f *.o original sobel_optimized

.PHONY: all clean
