import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = np.array([16, 32, 64])
h = 2*np.pi/N

velocity = np.array([
    0.02555411085867117,
    0.0063976044282789265,
    0.0015859093402614505
])

pressure = np.array([
    2.0796968494839625,
    0.5222002814921024,
    0.12822867507704916
])

energy = np.array([
    0.05111475184314985,
    0.012795618149984395,
    0.003171843831609072
])

iterations = np.array([
    125.099, 501.149, 2005.661
])

divergence = np.array([
    9.36659031279215e-14,
    9.88108076179667e-14,
    9.96693379844999e-14
])

print("\n===== FINAL GRID CONVERGENCE =====")

for name, error in [
    ("Velocity", velocity),
    ("Pressure", pressure),
    ("Kinetic energy", energy)
]:
    order = np.log(error[:-1]/error[1:])/np.log(2)

    print(name)
    print("16 to 32 order:", order[0])
    print("32 to 64 order:", order[1])
    print("Mean order:", np.mean(order))

# Grid convergence plot
plt.figure(figsize=(9,7))

plt.loglog(h, velocity, "o-", label="Velocity")
plt.loglog(h, pressure, "s-", label="Pressure")
plt.loglog(h, energy, "^-", label="Kinetic energy")

plt.loglog(
    h, velocity[0]*(h/h[0])**2,
    "k--", label="Second-order reference"
)

plt.xlabel("Grid spacing")
plt.ylabel("Relative error (%)")
plt.title("Taylor-Green Vortex: Grid Convergence")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("grid_convergence.png", dpi=300)
plt.close()

# Jacobi computational cost
plt.figure(figsize=(8,6))
plt.plot(N, iterations, "o-", linewidth=2)
plt.xlabel("Grid resolution N")
plt.ylabel("Mean Jacobi iterations per time step")
plt.title("Pressure Solver Iteration Cost")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("jacobi_grid_cost.png", dpi=300)
plt.close()

# Divergence comparison
plt.figure(figsize=(8,6))
plt.bar(["16 x 16", "32 x 32", "64 x 64"], divergence)
plt.ylabel("RMS velocity divergence")
plt.title("Discrete Incompressibility")
plt.tight_layout()
plt.savefig("grid_divergence.png", dpi=300)
plt.close()

np.savetxt(
    "grid_convergence.csv",
    np.column_stack([
        N, h, velocity, pressure,
        energy, divergence, iterations
    ]),
    delimiter=",",
    header="N,h,velocity_error_percent,pressure_error_percent,energy_error_percent,rms_divergence,mean_jacobi_iterations",
    comments=""
)

print("\nAll final convergence plots saved.")
