build:
	mpic++ -O0 -fopenmp -o dft_filter_hibrid dft_filter_hibrid.cpp

clean:
	rm -f dft_filter_hibrid
	rm -f hibrid_filtered_dft.jpg
	rm -f hibrid_original_copy.jpg

.PHONY: build clean

run:
# 	mpirun -np 9 --oversubscribe ./dft_filter_mpi ../pisica400.jpg
	mpirun -np 3  ./dft_filter_hibrid ../pisica400.jpg

