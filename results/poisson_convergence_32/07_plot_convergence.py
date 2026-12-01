import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

iterations = []
residuals = []

with open("jacobi_convergence.log") as f:
    for line in f:
        match = re.search(
            r"Jacobi (\d+) RMS residual ([0-9.eE+-]+)",
            line
        )

        if match:
            iterations.append(int(match.group(1)))
            residuals.append(float(match.group(2)))

iterations = np.array(iterations)
residuals = np.array(residuals)

assert len(iterations) > 0

# Theoretical convergence for the manufactured problem
h = 2*np.pi/32
theoretical = np.cos(h)**iterations

plt.figure(figsize=(9, 6))

plt.semilogy(
    iterations, residuals,
    linewidth=2.5,
    label="OpenSBLI numerical residual"
)

plt.semilogy(
    iterations, theoretical,
    "--", linewidth=1.5,
    label="Theoretical convergence"
)

plt.axhline(
    1e-10, linestyle=":",
    color="red",
    label="Convergence tolerance"
)

plt.scatter(
    iterations[-1], residuals[-1],
    color="red", zorder=5
)

plt.xlabel("Jacobi iteration")
plt.ylabel("RMS Poisson residual")
plt.title("Jacobi Pressure-Poisson Convergence")
plt.grid(True, which="both", alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig("jacobi_convergence.png", dpi=300)

np.savetxt(
    "jacobi_convergence.csv",
    np.column_stack(
        [iterations, residuals, theoretical]
    ),
    delimiter=",",
    header="iteration,numerical_residual,theoretical_residual",
    comments=""
)

print("Iterations:", iterations[-1])
print("Final residual:", residuals[-1])
print("Convergence plot saved.")
