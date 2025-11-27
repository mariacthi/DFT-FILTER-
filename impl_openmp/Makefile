build:
	g++ -O0 -fopenmp -o dft_filter_openmp dft_filter_openmp.cpp

clean:
	rm -f dft_filter_openmp
	rm -f openmp_filtered_dft.jpg
	rm -f openmp_original_copy.jpg
.PHONY: build clean

run: 
	./dft_filter_openmp ../pisica400.jpg