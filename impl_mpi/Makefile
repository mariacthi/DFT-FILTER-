build:
	mpic++ -O0 -o dft_filter_mpi dft_filter_mpi.cpp

clean:
	rm -f dft_filter_mpi
	rm -f mpi_filtered_dft.jpg
	rm -f mpi_original_copy.jpg

.PHONY: build clean

run:
	mpirun -np 3 ./dft_filter_mpi ../pisica400.jpg

