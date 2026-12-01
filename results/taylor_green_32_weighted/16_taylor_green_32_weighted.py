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

# ==========================================
# PRESSURE PROJECTION
# ==========================================

p = DataObject("p_old")
pn = DataObject("p_new")
rhs = DataObject("pressure_rhs")
res = DataObject("pressure_residual")

uc = DataObject("u_corrected")
vc = DataObject("v_corrected")

initial.add_equations([
    Eq(p, 0),
    Eq(pn, 0),
    Eq(rhs, 0),
    Eq(uc, 0),
    Eq(vc, 0)
])

US = block.location_dataset("u_star").base
VS = block.location_dataset("v_star").base
P = block.location_dataset("p_old").base

# Compatible staggered divergence
pressure_source = UserDefinedEquations()
pressure_source.computation_name = "Pressure Poisson RHS"

pressure_source.add_equations(
    OpenSBLIEq(
        block.location_dataset("pressure_rhs"),
        ((US[0,0]-US[-1,0])/dx
        +(VS[0,0]-VS[0,-1])/dy)/dt
    )
)

# Five-point pressure Laplacian
lap_p = (
    CentralDerivative(p, x, x)
    + CentralDerivative(p, y, y)
)

# Jacobi pressure update
jacobi = UserDefinedEquations()
jacobi.computation_name = "Jacobi pressure update"
jacobi.kernel_merge = True

jacobi.add_equations(
    Eq(pn, p + dx**2*(lap_p-rhs)/6)
)

pressure_copy = UserDefinedEquations()
pressure_copy.computation_name = "Copy pressure"
pressure_copy.add_equations(Eq(p, pn))

# Local pressure residual
residual_eq = UserDefinedEquations()
residual_eq.computation_name = "Pressure residual"
residual_eq.kernel_merge = True
residual_eq.add_equations(Eq(res, lap_p-rhs))

# Global squared residual
from opensbli.core.opensbliobjects import ReductionSum

residual_sum = ReductionSum("pressure_residual_sum")

reduction_eq = UserDefinedEquations()
reduction_eq.computation_name = "Global pressure residual"

reduction_eq.add_equations(
    OpenSBLIEq(
        residual_sum,
        residual_sum + res**2
    )
)

# Compatible staggered pressure gradient
correction = UserDefinedEquations()
correction.computation_name = "Velocity correction"

correction.add_equations([
    OpenSBLIEq(
        block.location_dataset("u_corrected"),
        US[0,0]-dt*(P[1,0]-P[0,0])/dx
    ),
    OpenSBLIEq(
        block.location_dataset("v_corrected"),
        VS[0,0]-dt*(P[0,1]-P[0,0])/dy
    )
])

# Advance corrected velocities to the next time step
velocity_copy = UserDefinedEquations()
velocity_copy.computation_name = "Advance velocity fields"

velocity_copy.add_equations([
    Eq(u, uc),
    Eq(v, vc)
])

block.set_equations([
    initial,
    interpolation,
    predictor,
    pressure_source,
    jacobi,
    pressure_copy,
    residual_eq,
    reduction_eq,
    correction,
    velocity_copy
])

# Configure HDF5 output
h5 = iohdf5(
    arrays=[
        u, v, us, vs, X, Y,
        v_at_u, u_at_v,
        p, pn, rhs, res, uc, vc
    ],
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


from sympy import Idx
from opensbli.code_generation.algorithm.algorithm import DoLoop
from opensbli.code_generation.opsc import WriteString

# Construct periodic exchanges for any field
def periodic_exchanges(names):
    arrays = [
        block.location_dataset(name)
        for name in names
    ]

    return [
        PeriodicBC(direction, side).apply(arrays, block)
        for direction in range(ndim)
        for side in range(2)
    ]

star_exchanges = periodic_exchanges(
    ["u_star", "v_star"]
)

pressure_exchanges = periodic_exchanges(
    ["p_old"]
)

# Residual-controlled pressure iteration
iterator = Idx("stage", (0, 9999))
iterator.restart = None

jacobi_loop = DoLoop(iterator)

report = WriteString(
    'ops_printf("Jacobi %d RMS residual %.16e\\n", '
    'stage+1, sqrt(pressure_residual_sum_B0_out/'
    '(block0np0*block0np1)));'
)

stop = WriteString([
    'if (pressure_residual_sum_B0_out < '
    '1.0e-20*block0np0*block0np1) {',
    'ops_printf("Jacobi converged after %d iterations\\n", stage+1);',
    'break;',
    '}'
])

jacobi_loop.add_components(
    pressure_exchanges
    + jacobi.Kernels
    + pressure_copy.Kernels
    + pressure_exchanges
    + residual_eq.Kernels
    + reduction_eq.Kernels
    + [report, stop]
)

# Assemble the complete single-step projection
algorithm.prg.components = (
    initial.Kernels
    + velocity_exchanges
    + interpolation.Kernels
    + predictor.Kernels
    + star_exchanges
    + pressure_source.Kernels
    + [jacobi_loop]
    + correction.Kernels
    + [h5]
)

print("\n===== PROJECTION KERNELS =====")

for eq_class in [
    pressure_source,
    jacobi,
    residual_eq,
    reduction_eq,
    correction
]:
    for kernel in eq_class.Kernels:
        print("Kernel:", kernel.kernelname)
        print("Equations:", kernel.equations)
        print("Stencils:", kernel.get_stencils())

print("\n===== FULL PROJECTION GENERATION =====")


# Physical time advancement
nsteps = 1000

time_iterator = Idx("iter", (0, nsteps-1))
time_iterator.restart = None

time_loop = DoLoop(time_iterator)

# Stop the simulation if pressure fails to converge
check_pressure = WriteString([
    'if (!(pressure_residual_sum_B0_out < '
    '1.0e-20*block0np0*block0np1)) {',
    'ops_printf("Pressure convergence failed\\n");',
    'ops_exit();',
    'return 1;',
    '}'
])

# Avoid printing every inner Jacobi iteration
jacobi_loop.components = (
    pressure_exchanges
    + jacobi.Kernels
    + pressure_copy.Kernels
    + pressure_exchanges
    + residual_eq.Kernels
    + reduction_eq.Kernels
    + [stop]
)

advance_time = WriteString(
    'simulation_time = (iter+1)*dt;'
)


report_time = WriteString(
    'ops_printf("Time step %d time %.8f Jacobi iterations %d RMS residual %.16e\\n", iter+1, simulation_time, stage+1, sqrt(pressure_residual_sum_B0_out/(block0np0*block0np1)));'
)

time_loop.add_components(
    velocity_exchanges
    + interpolation.Kernels
    + predictor.Kernels
    + star_exchanges
    + pressure_source.Kernels
    + [jacobi_loop, check_pressure]
    + correction.Kernels
    + velocity_copy.Kernels
    + [advance_time, report_time]
)

algorithm.prg.components = (
    initial.Kernels
    + [time_loop]
    + [h5]
)

print("\n===== TAYLOR GREEN TIME LOOP =====")
print("Physical time steps:", nsteps)
print("Maximum Jacobi iterations per step: 2000")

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
