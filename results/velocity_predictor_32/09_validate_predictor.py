import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 32
h = 2*np.pi/N
dt = 0.001
nu = 0.01

# Read OpenSBLI results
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

    vu = read_field("v_at_u_B0")
    uv = read_field("u_at_v_B0")

# Independent analytical initialisation
u_exact = np.sin(x+h/2)*np.cos(y)
v_exact = -np.cos(x)*np.sin(y+h/2)

# Periodic neighbouring values
def east(a):
    return np.roll(a, -1, axis=1)

def west(a):
    return np.roll(a, 1, axis=1)

def north(a):
    return np.roll(a, -1, axis=0)

def south(a):
    return np.roll(a, 1, axis=0)

# Central differences
def Dx(a):
    return (east(a)-west(a))/(2*h)

def Dy(a):
    return (north(a)-south(a))/(2*h)

def lap(a):
    return (
        east(a)+west(a)
        +north(a)+south(a)-4*a
    )/h**2

# Independent staggered interpolation
vu_ref = (
    v+east(v)+south(v)+east(south(v))
)/4

uv_ref = (
    u+west(u)+north(u)+west(north(u))
)/4

# Independent velocity predictor
us_ref = u + dt*(
    -u*Dx(u)-vu_ref*Dy(u)+nu*lap(u)
)

vs_ref = v + dt*(
    -uv_ref*Dx(v)-v*Dy(v)+nu*lap(v)
)

# Compatible staggered divergence
def divergence(a, b):
    return (a-west(a))/h + (b-south(b))/h

div_initial = divergence(u, v)
div_star = divergence(us, vs)

def rms(a):
    return np.sqrt(np.mean(a**2))

print("\n===== VELOCITY PREDICTOR VALIDATION =====")

errors = {
    "Initial u error": np.max(np.abs(u-u_exact)),
    "Initial v error": np.max(np.abs(v-v_exact)),
    "v_at_u interpolation error": np.max(np.abs(vu-vu_ref)),
    "u_at_v interpolation error": np.max(np.abs(uv-uv_ref)),
    "u_star maximum error": np.max(np.abs(us-us_ref)),
    "v_star maximum error": np.max(np.abs(vs-vs_ref))
}

for name, value in errors.items():
    print(name, ":", value)

print("Initial RMS divergence:", rms(div_initial))
print("Predicted RMS divergence:", rms(div_star))

passed = all(
    np.isfinite(value) and value < 1e-12
    for value in errors.values()
)

print("Predictor validation:", "PASS" if passed else "FAIL")

# Plot intermediate velocity fields
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

fields = [us, vs, div_star]

titles = [
    "Predicted horizontal velocity",
    "Predicted vertical velocity",
    "Predicted velocity divergence"
]

for ax, field, title in zip(axes, fields, titles):
    c = ax.contourf(x, y, field, 40, cmap="coolwarm")
    fig.colorbar(c, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

plt.tight_layout()
plt.savefig("velocity_predictor_validation.png", dpi=300)

print("Plot saved: velocity_predictor_validation.png")
