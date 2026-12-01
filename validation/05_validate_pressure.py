import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 32
h = 2.0*np.pi/N

# Read OpenSBLI output
with h5py.File("opensbli_output.h5", "r") as f:

    block = f["opensbliblock00"]

    def read_field(name):
        data = np.asarray(block[name]).squeeze()

        # Remove halo cells
        hy = (data.shape[0] - N)//2
        hx = (data.shape[1] - N)//2

        return data[hy:hy+N, hx:hx+N]

    p = read_field("p_old_B0")
    x = read_field("x0_B0")
    y = read_field("x1_B0")
    rhs = read_field("pressure_rhs_B0")

# Analytical pressure
p_exact = np.cos(x)*np.cos(y)

# Remove arbitrary constant pressure offset
mean_pressure = np.mean(p)
p = p - mean_pressure
p_exact = p_exact - np.mean(p_exact)

# Pressure error
error = p - p_exact

l2_error = np.sqrt(np.mean(error**2))

relative_error = (
    np.linalg.norm(error) /
    np.linalg.norm(p_exact)
)

max_error = np.max(np.abs(error))

# Periodic discrete Laplacian
laplacian = (
    np.roll(p, 1, axis=0)
    + np.roll(p, -1, axis=0)
    + np.roll(p, 1, axis=1)
    + np.roll(p, -1, axis=1)
    - 4*p
)/h**2

# Poisson residual
residual = laplacian - rhs

print("\n===== PRESSURE VALIDATION =====")
print("Grid shape:", p.shape)
print("Mean pressure:", mean_pressure)
print("Mean RHS:", np.mean(rhs))
print("L2 pressure error:", l2_error)
print("Relative L2 error:", relative_error)
print("Percentage error:", 100*relative_error)
print("Maximum absolute error:", max_error)
print("RMS Poisson residual:",
      np.sqrt(np.mean(residual**2)))
print("Maximum Poisson residual:",
      np.max(np.abs(residual)))

# Generate validation plots
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

levels = np.linspace(-1.01, 1.01, 41)

for ax, field, title in zip(
    axes,
    [p, p_exact, error],
    ["Numerical pressure",
     "Analytical pressure",
     "Pressure error"]
):
    if title == "Pressure error":
        contour = ax.contourf(
            x, y, field, 40, cmap="coolwarm"
        )
    else:
        contour = ax.contourf(
            x, y, field, levels=levels,
            cmap="coolwarm"
        )

    fig.colorbar(contour, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

plt.tight_layout()
plt.savefig("pressure_validation.png", dpi=300)

print("\nPlot saved: pressure_validation.png")
