build:
	g++ -O0 -pthread -o dft_filter_pthread_dummy dft_filter_pthread_dummy.cpp 
	g++ -O0 -pthread -o dft_filter_pthread dft_filter_pthread.cpp

clean:
	rm -f dft_filter_pthread_dummy
	rm -f dft_filter_pthread
	rm -f pthread_filtered_dft.jpg
	rm -f pthread_original_copy.jpg

.PHONY: build clean

run:
	./dft_filter_pthread_dummy ../pisica400.jpg
	./dft_filter_pthread ../pisica400.jpg
