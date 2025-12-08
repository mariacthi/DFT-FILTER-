build:
# 	mpic++ -O0 -o dft_filter_mpi dft_filter_mpi.cpp
	mpic++ -O0 -o cod_nou cod_nou.cpp

clean:
	rm -f dft_filter_mpi
	rm -f mpi_filtered_dft.jpg
	rm -f mpi_original_copy.jpg

.PHONY: build clean

run:
# 	mpirun -np 9 --oversubscribe ./dft_filter_mpi ../pisica400.jpg
	mpirun -np 3  ./cod_nou ../pisica400.jpg
