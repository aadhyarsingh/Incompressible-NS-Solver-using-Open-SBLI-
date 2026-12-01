import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 32
h = 2*np.pi/N
dt = 0.001

with h5py.File("opensbli_output.h5", "r") as f:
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

    us = read_field("u_star_B0")
    vs = read_field("v_star_B0")

    uc = read_field("u_corrected_B0")
    vc = read_field("v_corrected_B0")

    p = read_field("p_old_B0")
    rhs = read_field("pressure_rhs_B0")

def east(a):
    return np.roll(a, -1, axis=1)

def west(a):
    return np.roll(a, 1, axis=1)

def north(a):
    return np.roll(a, -1, axis=0)

def south(a):
    return np.roll(a, 1, axis=0)

def divergence(a, b):
    return (a-west(a))/h + (b-south(b))/h

def lap(a):
    return (
        east(a)+west(a)
        +north(a)+south(a)-4*a
    )/h**2

def rms(a):
    return np.sqrt(np.mean(a**2))

# Divergence at each projection stage
div_initial = divergence(u, v)
div_star = divergence(us, vs)
div_corrected = divergence(uc, vc)

# Independent pressure source
rhs_ref = div_star/dt

# Independent velocity correction
uc_ref = us-dt*(east(p)-p)/h
vc_ref = vs-dt*(north(p)-p)/h

# Pressure residual
residual = lap(p)-rhs

# Verify discrete projection identity
identity_error = div_corrected + dt*residual

rhs_error = np.max(np.abs(rhs-rhs_ref))
u_error = np.max(np.abs(uc-uc_ref))
v_error = np.max(np.abs(vc-vc_ref))

print("\n===== PROJECTION VALIDATION =====")

print("Initial RMS divergence:", rms(div_initial))
print("Predicted RMS divergence:", rms(div_star))
print("Corrected RMS divergence:", rms(div_corrected))

print("Maximum corrected divergence:",
      np.max(np.abs(div_corrected)))

print("Mean pressure RHS:", np.mean(rhs))
print("Mean pressure:", np.mean(p))
print("RMS pressure residual:", rms(residual))

print("Pressure RHS error:", rhs_error)
print("Horizontal correction error:", u_error)
print("Vertical correction error:", v_error)

print("Projection identity error:",
      rms(identity_error))

print("Divergence reduction factor:",
      rms(div_star)/max(rms(div_corrected), 1e-30))

passed = (
    rms(div_corrected) < 2e-13
    and rms(residual) < 1e-10
    and rhs_error < 1e-12
    and u_error < 1e-12
    and v_error < 1e-12
    and abs(np.mean(rhs)) < 1e-12
    and rms(identity_error) < 1e-12
)

print("Projection validation:",
      "PASS" if passed else "FAIL")

# Visualise projection results
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

fields = [
    us, vs, div_star,
    uc, vc, div_corrected
]

titles = [
    "Predicted u",
    "Predicted v",
    "Predicted divergence",
    "Corrected u",
    "Corrected v",
    "Corrected divergence"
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

plt.tight_layout()
plt.savefig("projection_validation.png", dpi=300)

print("Plot saved: projection_validation.png")
