import h5py
import numpy as np
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with h5py.File("opensbli_output.h5", "r") as f:

    def constant(name):
        return float(np.asarray(f[name]).ravel()[0])

    N = int(constant("block0np0"))
    h = constant("Delta0block0")
    dt = constant("dt")
    nu = constant("nu")
    t = constant("simulation_time")

    block = f["opensbliblock00"]

    def read_field(name):
        a = np.asarray(block[name]).squeeze()
        hy = (a.shape[0]-N)//2
        hx = (a.shape[1]-N)//2
        return a[hy:hy+N, hx:hx+N]

    x = read_field("x0_B0")
    y = read_field("x1_B0")
    u = read_field("u0_B0")
    v = read_field("u1_B0")
    p = read_field("p_old_B0")
    rhs = read_field("pressure_rhs_B0")

# Analytical staggered velocity solution
u_exact = (
    np.sin(x+h/2)*np.cos(y)
    *np.exp(-2*nu*t)
)

v_exact = (
    -np.cos(x)*np.sin(y+h/2)
    *np.exp(-2*nu*t)
)

p_exact = (
    0.25*(np.cos(2*x)+np.cos(2*y))
    *np.exp(-4*nu*t)
)

# Remove arbitrary pressure offset
p = p-np.mean(p)
p_exact = p_exact-np.mean(p_exact)

def east(a):
    return np.roll(a, -1, axis=1)

def west(a):
    return np.roll(a, 1, axis=1)

def north(a):
    return np.roll(a, -1, axis=0)

def south(a):
    return np.roll(a, 1, axis=0)

def rms(a):
    return np.sqrt(np.mean(a**2))

def relative_error(a, exact):
    return np.linalg.norm(a-exact)/np.linalg.norm(exact)

div = (u-west(u))/h + (v-south(v))/h

lap_p = (
    east(p)+west(p)+north(p)+south(p)-4*p
)/h**2

residual = lap_p-rhs

# Kinetic energy
energy = 0.5*np.mean(u**2+v**2)
energy_exact = 0.25*np.exp(-4*nu*t)

energy_error = abs(
    energy-energy_exact
)/energy_exact

print("\n===== TAYLOR GREEN VALIDATION =====")
print("Grid:", N, "x", N)
print("Final time:", t)
print("Time step:", dt)
print("Viscosity:", nu)

print("\nVelocity and pressure errors:")
print("Relative u error (%):",
      100*relative_error(u,u_exact))
print("Relative v error (%):",
      100*relative_error(v,v_exact))
print("Relative pressure error (%):",
      100*relative_error(p,p_exact))

print("\nIncompressibility:")
print("RMS divergence:", rms(div))
print("Maximum divergence:", np.max(np.abs(div)))
print("RMS pressure residual:", rms(residual))

print("\nKinetic energy:")
print("Initial energy:", 0.25)
print("Numerical final energy:", energy)
print("Analytical final energy:", energy_exact)
print("Relative energy error (%):", 100*energy_error)

# Final field comparison
fig, axes = plt.subplots(3, 3, figsize=(15, 13))

fields = [
    u, u_exact, u-u_exact,
    v, v_exact, v-v_exact,
    p, p_exact, p-p_exact
]

titles = [
    "Numerical u", "Analytical u", "u error",
    "Numerical v", "Analytical v", "v error",
    "Numerical pressure", "Analytical pressure",
    "Pressure error"
]

for ax, field, title in zip(
    axes.flat, fields, titles
):
    c = ax.contourf(x, y, field, 40, cmap="coolwarm")
    fig.colorbar(c, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

plt.suptitle("Taylor-Green Vortex at t = %.3f" % t)
plt.tight_layout()
plt.savefig("taylor_green_validation.png", dpi=300)

# Velocity magnitude at pressure locations
u_center = 0.5*(u+west(u))
v_center = 0.5*(v+south(v))

speed = np.sqrt(u_center**2+v_center**2)

plt.figure(figsize=(7,6))
plt.contourf(x,y,speed,40,cmap="viridis")
plt.colorbar(label="Velocity magnitude")
plt.streamplot(
    x[0,:], y[:,0],
    u_center, v_center,
    color="white", density=1.5
)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Taylor-Green Vortex Streamlines")
plt.axis("equal")
plt.tight_layout()
plt.savefig("taylor_green_streamlines.png",dpi=300)

# Pressure convergence throughout simulation
steps = []
times = []
counts = []
residuals = []

pattern = (
    r"Time step (\d+) time ([0-9.eE+-]+) "
    r"Jacobi iterations (\d+) "
    r"RMS residual ([0-9.eE+-]+)"
)

with open("taylor_green.log") as f:
    for line in f:
        m = re.search(pattern,line)
        if m:
            steps.append(int(m.group(1)))
            times.append(float(m.group(2)))
            counts.append(int(m.group(3)))
            residuals.append(float(m.group(4)))

if steps:
    print("\nPressure solver statistics:")
    print("Completed steps:", len(steps))
    print("Mean Jacobi iterations:", np.mean(counts))
    print("Total Jacobi iterations:", np.sum(counts))
    print("Maximum RMS residual:", np.max(residuals))
    print("All pressure solves converged:",
          np.all(np.array(residuals)<1e-10))

    fig, axes = plt.subplots(2,1,figsize=(9,8))

    axes[0].plot(times,counts)
    axes[0].set_ylabel("Jacobi iterations")
    axes[0].set_xlabel("Physical time")
    axes[0].grid(alpha=0.3)

    axes[1].semilogy(times,residuals)
    axes[1].axhline(
        1e-10,color="red",linestyle="--",
        label="Tolerance"
    )
    axes[1].set_xlabel("Physical time")
    axes[1].set_ylabel("RMS pressure residual")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("taylor_green_convergence.png",dpi=300)

    np.savetxt(
        "taylor_green_history.csv",
        np.column_stack([steps,times,counts,residuals]),
        delimiter=",",
        header="step,time,jacobi_iterations,rms_residual",
        comments=""
    )

print("\nValidation plots saved.")
