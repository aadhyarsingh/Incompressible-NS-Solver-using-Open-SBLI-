from opensbli import *
from sympy import Eq, sin, cos
from opensbli.code_generation.algorithm.algorithm import (
    MainPrg, TraditionalAlgorithmRK
)
from opensbli.core.kernel import ConstantsToDeclare
from opensbli.utilities.helperfunctions import (
    substitute_simulation_parameters
)

# ==========================================
# MILESTONE 5: VELOCITY PREDICTOR
# ==========================================

ndim = 2
SimulationDataType.set_datatype(Double)

block = SimulationBlock(ndim, block_number=0)

boundaries = []
for direction in range(ndim):
    for side in range(2):
        boundaries.append(PeriodicBC(direction, side))

block.set_block_boundaries(boundaries)

cent = Central(2)
block.set_discretisation_schemes({cent.name: cent})

# Velocity fields
u = DataObject("u0")
v = DataObject("u1")

us = DataObject("u_star")
vs = DataObject("v_star")

X = DataObject("x0")
Y = DataObject("x1")

# Coordinates for derivatives
x = CoordinateObject("x0")
y = CoordinateObject("x1")

x.set_direction(0)
y.set_direction(1)

# Numerical constants
dx = ConstantObject("Delta0block0")
dy = ConstantObject("Delta1block0")

dt = ConstantObject("dt")
nu = ConstantObject("nu")

# Staggered Taylor-Green initialisation
initial = GridBasedInitialisation()

initial.add_equations([
    Eq(X, dx*block.grid_indexes[0]),
    Eq(Y, dy*block.grid_indexes[1]),

    Eq(u, sin(X + dx/2)*cos(Y)),
    Eq(v, -cos(X)*sin(Y + dy/2)),

    Eq(us, 0),
    Eq(vs, 0)
])

# Spatial derivatives
ux = CentralDerivative(u, x)
uy = CentralDerivative(u, y)

vx = CentralDerivative(v, x)
vy = CentralDerivative(v, y)

lap_u = (
    CentralDerivative(u, x, x)
    + CentralDerivative(u, y, y)
)

lap_v = (
    CentralDerivative(v, x, x)
    + CentralDerivative(v, y, y)
)

# Temporary transverse velocity fields
v_at_u = DataObject("v_at_u")
u_at_v = DataObject("u_at_v")

# Predictor equations
predictor_u = Eq(
    us,
    u + dt*(-u*ux - v_at_u*uy + nu*lap_u)
)

predictor_v = Eq(
    vs,
    v + dt*(-u_at_v*vx - v*vy + nu*lap_v)
)

predictor = UserDefinedEquations()
predictor.computation_name = "Velocity predictor"
predictor.kernel_merge = True

predictor.add_equations([
    predictor_u,
    predictor_v
])

# Register equations
# Staggered transverse velocity interpolation
from sympy import Rational
from opensbli.equation_types.opensbliequations import OpenSBLIEq

U = block.location_dataset("u0").base
V = block.location_dataset("u1").base

interpolation = UserDefinedEquations()
interpolation.computation_name = "Staggered velocity interpolation"

interpolation.add_equations([
    OpenSBLIEq(
        block.location_dataset("v_at_u"),
        Rational(1,4)*(
            V[0,0] + V[1,0]
            + V[0,-1] + V[1,-1]
        )
    ),
    OpenSBLIEq(
        block.location_dataset("u_at_v"),
        Rational(1,4)*(
            U[0,0] + U[-1,0]
            + U[0,1] + U[-1,1]
        )
    )
])

block.set_equations([
    initial,
    interpolation,
    predictor
])

# Configure HDF5 output
h5 = iohdf5(
    arrays=[u, v, us, vs, X, Y, v_at_u, u_at_v],
    iotype="Write",
    write_constants=True
)

block.setio([h5])


print("\n===== VELOCITY PREDICTOR EQUATIONS =====")
print(predictor_u)
print(predictor_v)

block.discretise()

print("\n===== PREDICTOR KERNELS =====")

for kernel in predictor.Kernels:
    print("\nKernel:", kernel.kernelname)
    print("Equations:", kernel.equations)
    print("Stencils:", kernel.get_stencils())

print("\nPredictor discretisation completed.")

# ==========================================
# PERIODIC VELOCITY EXCHANGES
# ==========================================

velocity_arrays = [
    block.location_dataset("u0"),
    block.location_dataset("u1")
]

velocity_exchanges = []

for direction in range(ndim):
    for side in range(2):

        bc = PeriodicBC(direction, side)

        velocity_exchanges.append(
            bc.apply(velocity_arrays, block)
        )

print("\n===== INTERPOLATION KERNELS =====")

for kernel in interpolation.Kernels:
    print("Kernel:", kernel.kernelname)
    print("Equations:", kernel.equations)
    print("Stencils:", kernel.get_stencils())

print("\nPeriodic exchanges:", len(velocity_exchanges))

# ==========================================
# CUSTOM PREDICTOR ALGORITHM
# ==========================================

class PredictorAlgorithm(TraditionalAlgorithmRK):

    def __init__(self, block):

        self.blocks = [block]
        self.MultiBlock = False
        self.block_descriptions = []
        self.simulation_monitor = None
        self.time_advance_arrays = []
        self.ntimers = 0
        self.datatype = SimulationDataType.dtype()

        self.prg = MainPrg()

        self.add_block_names(self.blocks)

        self.definitions_and_declarations = (
            self.get_definitions_declarations(self.blocks)
        )

        h5.check_datasets(block)
        h5.dynamic_fname = False

        self.prg.add_components(initial.Kernels)
        self.prg.add_components(velocity_exchanges)
        self.prg.add_components(interpolation.Kernels)
        self.prg.add_components(predictor.Kernels)
        self.prg.add_components(h5)


algorithm = PredictorAlgorithm(block)

# Required simulation time constant
simulation_time = ConstantObject("simulation_time")
simulation_time.value = 0.0

ConstantsToDeclare.constants.append(simulation_time)

# Generate OPS application
print("\n===== FULL PREDICTOR CODE GENERATION =====")

OPSC(algorithm, OPS_V2=True)

simulation_parameters = {
    "block0np0": "32",
    "block0np1": "32",
    "Delta0block0": "6.283185307179586/block0np0",
    "Delta1block0": "6.283185307179586/block0np1",
    "dt": "0.001",
    "nu": "0.01"
}

substitute_simulation_parameters(
    simulation_parameters.keys(),
    simulation_parameters.values()
)

print("\nVelocity predictor generation completed.")
