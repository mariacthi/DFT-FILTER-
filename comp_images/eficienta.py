import matplotlib.pyplot as plt

threads = [1, 2, 4, 8, 12, 16, 32]

times_openmp  = [54.0, 40.0, 20.9, 12.0, 8.2, 6.35, 3.55]
times_mpi     = [80.0, 41.61, 36.8, 19.03, 10.88, 9.53, 7.58]
times_pthread = [55.6, 28.34, 19.09, 13.34, 8.11, 7.61, 4.52]

def compute_efficiency(times, threads):
    speedup = [times[0] / t for t in times]
    return [speedup[i] / threads[i] for i in range(len(threads))]

eff_openmp  = compute_efficiency(times_openmp, threads)
eff_mpi     = compute_efficiency(times_mpi, threads)
eff_pthread = compute_efficiency(times_pthread, threads)

plt.figure(figsize=(8,5))

plt.plot(threads, eff_openmp, marker='o', label="OpenMP")
plt.plot(threads, eff_mpi, marker='s', label="MPI")
plt.plot(threads, eff_pthread, marker='^', label="Pthreads")

plt.xlabel("Threads / Procese")
plt.ylabel("Eficiență")
plt.title("Eficiență comparativă OpenMP vs MPI vs Pthreads")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("eficienta_comparativa.png", dpi=150)
plt.show()
