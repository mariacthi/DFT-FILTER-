import matplotlib.pyplot as plt

threads = [1, 2, 4, 8, 12, 16, 32]
times = [55.6, 28.34, 19.09, 13.34, 8.11, 7.61, 4.52]

speedup = []
for t in times:
    speedup.append(times[0] / t)

efficiency = []
for i in range(len(threads)):
    efficiency.append(speedup[i] / threads[i])

plt.plot(threads, efficiency, marker='o')
plt.xlabel("Threads")
plt.ylabel("Eficienta")
plt.title("Grafic Eficienta")
plt.grid(True)
plt.tight_layout()
plt.savefig("efficiency_pthreads.png", dpi=150)
plt.show()
