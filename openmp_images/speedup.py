import matplotlib.pyplot as plt

threads = [1, 2, 4, 8, 12, 16, 32]
times = [54.0, 40.0, 20.9, 12.0, 8.2, 6.35, 3.55]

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
