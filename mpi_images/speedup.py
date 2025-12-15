import matplotlib.pyplot as plt

threads = [1, 2, 4, 8, 12, 16, 32]
times = [80.0, 41.61, 36.8, 19.03, 10.88, 9.53, 7.58]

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
plt.savefig("speedup.png", dpi=150)
plt.show()
