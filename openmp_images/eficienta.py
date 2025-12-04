import matplotlib.pyplot as plt

threads = [1, 2, 4, 8, 12, 16, 32]
times = [54.0, 40.0, 20.9, 12.0, 8.2, 6.35, 3.55]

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
plt.savefig("efficiency.png", dpi=150)
plt.show()
