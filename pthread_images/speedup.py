import matplotlib.pyplot as plt

threads = [1, 2, 4, 8, 12, 16, 32]
times = [55.6, 28.34, 19.09, 13.34, 8.11, 7.61, 4.52]

speedup = []
for t in times:
    speedup.append(times[0] / t)

plt.figure(figsize=(8,5))
plt.plot(threads, speedup, marker='o', label="Speedup")

plt.xlabel("Threads")
plt.ylabel("Speedup")
plt.title("Grafic Speedup")
plt.grid(True)
plt.tight_layout()
plt.savefig("speedup_pthreads.png", dpi=150)
plt.show()
