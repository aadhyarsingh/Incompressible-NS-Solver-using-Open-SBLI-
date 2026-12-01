from opensbli import *
from sympy import Eq, Idx, cos
from opensbli.code_generation.algorithm.algorithm import DoLoop

# ==============================================
# JACOBI PRESSURE-POISSON SOLVER
# OpenSBLI incompressible NS development
# ==============================================

ndim = 2
SimulationDataType.set_datatype(Double)

# 1. Computational block
block = SimulationBlock(ndim, block_number=0)

# 2. Periodic boundaries
boundaries = []

for direction in range(ndim):
    boundaries.append(PeriodicBC(direction, 0))
    boundaries.append(PeriodicBC(direction, 1))

block.set_block_boundaries(boundaries)

# 3. Spatial discretisation
cent = Central(2)
block.set_discretisation_schemes({cent.name: cent})

# 4. Pressure datasets
p_old = DataObject("p_old")
p_new = DataObject("p_new")
rhs = DataObject("pressure_rhs")

# 5. Coordinate directions
x0 = CoordinateObject("x0")
x1 = CoordinateObject("x1")

x0.set_direction(0)
x1.set_direction(1)

h = ConstantObject("Delta0block0")

# 6. Pressure Laplacian
laplacian = (
    CentralDerivative(p_old, x0, x0)
    + CentralDerivative(p_old, x1, x1)
)

# 7. Correct Jacobi update
jacobi_equation = Eq(
    p_new,
    p_old + (h**2 / 4)*(laplacian - rhs)
)

jacobi = UserDefinedEquations()
jacobi.computation_name = "Jacobi pressure update"
jacobi.kernel_merge = True
jacobi.add_equations(jacobi_equation)

# 8. Pressure copy
pressure_copy = UserDefinedEquations()
pressure_copy.computation_name = "Copy Jacobi pressure"
pressure_copy.add_equations(Eq(p_old, p_new))

# 9. Initialise pressure and Poisson RHS
initial = GridBasedInitialisation()

X = DataObject("x0")
Y = DataObject("x1")

initial.add_equations([
    Eq(X, block.deltas[0]*block.grid_indexes[0]),
    Eq(Y, block.deltas[1]*block.grid_indexes[1]),
    Eq(p_old, 0),
    Eq(p_new, 0),
    Eq(rhs, -2*cos(X)*cos(Y))
])

# 10. Register all equation classes
# Local pressure-Poisson residual
pressure_residual = DataObject("pressure_residual")

residual_eq = UserDefinedEquations()
residual_eq.computation_name = "Pressure Poisson residual"
residual_eq.kernel_merge = True

residual_eq.add_equations(
    Eq(pressure_residual, laplacian - rhs)
)

# Global squared residual reduction
from opensbli.core.opensbliobjects import ReductionSum
from opensbli.equation_types.opensbliequations import OpenSBLIEq

residual_sum = ReductionSum("pressure_residual_sum")

reduction_eq = UserDefinedEquations()
reduction_eq.computation_name = "Global pressure residual"

reduction_eq.add_equations(
    OpenSBLIEq(
        residual_sum,
        residual_sum + pressure_residual**2
    )
)

block.set_equations([
    initial,
    jacobi,
    pressure_copy,
    residual_eq,
    reduction_eq
])

# 11. Discretise
print("\nJacobi equation:")
print(jacobi_equation)

print("\nDiscretising equations...")

h5 = iohdf5(
    arrays=[p_old, p_new, rhs, X, Y],
    iotype="Write",
    write_constants=True
)

block.setio([h5])

block.discretise()


# 12. Inspect generated kernels
for name, equation_class in [
    ("INITIALISATION", initial),
    ("JACOBI UPDATE", jacobi),
    ("PRESSURE COPY", pressure_copy)
]:
    print("\n===== " + name + " =====")

    print("Number of kernels:",
          len(equation_class.Kernels))

    for kernel in equation_class.Kernels:
        print("Kernel:", kernel.kernelname)
        print("Equations:", kernel.equations)
        print("Stencils:", kernel.get_stencils())

# 13. Construct fixed Jacobi iteration loop
n_jacobi = 2000

iterator = Idx("jacobi_iter", (0, n_jacobi - 1))
iterator.restart = None

jacobi_loop = DoLoop(iterator)

jacobi_loop.add_components(
    jacobi.Kernels + pressure_copy.Kernels
)

# 14. Inspect generated algorithm
print("\n===== COMPLETE JACOBI LOOP =====")

print("Number of loop components:",
      len(jacobi_loop.components))

for line in jacobi_loop.opsc_code:
    print(line)

print("\nAlgorithm construction completed.")
from opensbli.code_generation.algorithm.algorithm import (
    MainPrg,
    TraditionalAlgorithmRK
)

class JacobiAlgorithm(TraditionalAlgorithmRK):

    def __init__(self, block, initial, jacobi_loop):

        self.blocks = [block]
        self.MultiBlock = False
        self.block_descriptions = []
        self.simulation_monitor = None
        self.time_advance_arrays = []
        self.ntimers = 0
        self.datatype = SimulationDataType.dtype()

        self.prg = MainPrg()

        # Reuse existing OpenSBLI declarations
        self.add_block_names(self.blocks)

        self.definitions_and_declarations = (
            self.get_definitions_declarations(self.blocks)
        )

        # Assemble the algorithm
        self.prg.add_components(initial.Kernels)
        self.prg.add_components(jacobi_loop)


algorithm = JacobiAlgorithm(
    block,
    initial,
    jacobi_loop
)

print("\n===== MAIN PROGRAM =====")

for component in algorithm.prg.components:
    print(type(component))

print("\nJacobi algorithm assembled.")

# Use an existing declared OpenSBLI loop counter
iterator = Idx("iter", (0, n_jacobi - 1))
iterator.restart = None
jacobi_loop.loop = iterator

# Generate the complete application
print("\n===== FULL CODE GENERATION =====")


# Periodic pressure exchanges
pressure_dataset = block.location_dataset("p_old")

pressure_exchanges = []

for direction in range(ndim):
    for side in range(2):

        bc = PeriodicBC(direction, side)

        exchange = bc.apply(
            [pressure_dataset], block
        )

        pressure_exchanges.append(exchange)

# Refresh pressure halos before every Jacobi update
jacobi_loop.components = (
    pressure_exchanges
    + jacobi.Kernels
    + pressure_copy.Kernels
)

print("\n===== PERIODIC PRESSURE EXCHANGES =====")
print("Number of exchanges:", len(pressure_exchanges))

for exchange in pressure_exchanges:
    print(exchange.computation_name)

print("Total loop components:",
      len(jacobi_loop.components))


h5.check_datasets(block)
h5.dynamic_fname = False

algorithm.prg.add_components(h5)


from opensbli.core.kernel import ConstantsToDeclare

simulation_time = ConstantObject("simulation_time")
simulation_time.value = 0.0

ConstantsToDeclare.constants.append(simulation_time)

# Evaluate the final pressure residual
# Refresh pressure halos after the final pressure copy
algorithm.prg.components = (
    initial.Kernels
    + [jacobi_loop]
    + pressure_exchanges
    + residual_eq.Kernels
    + reduction_eq.Kernels
    + [h5]
)

print("\n===== RESIDUAL KERNELS =====")

for eq_class in [residual_eq, reduction_eq]:
    for kernel in eq_class.Kernels:
        print("Kernel:", kernel.kernelname)
        print("Equations:", kernel.equations)

print("Registered reductions:", block.block_reductions)


# ==========================================
# Residual-controlled Jacobi iteration
# ==========================================

from opensbli.code_generation.opsc import WriteString

# Runtime convergence reporting
report_residual = WriteString(
    'ops_printf("Jacobi %d RMS residual %.16e\\n", '
    'iter+1, sqrt(pressure_residual_sum_B0_out/'
    '(block0np0*block0np1)));'
)

# Convergence-based termination
stop_condition = WriteString([
    'if (pressure_residual_sum_B0_out < '
    '1.0e-20*block0np0*block0np1) {',
    'ops_printf("Jacobi converged after %d iterations\\n", iter+1);',
    'break;',
    '}'
])

# Complete convergence-controlled loop
jacobi_loop.components = (
    pressure_exchanges
    + jacobi.Kernels
    + pressure_copy.Kernels
    + pressure_exchanges
    + residual_eq.Kernels
    + reduction_eq.Kernels
    + [report_residual, stop_condition]
)

# Assemble complete program
algorithm.prg.components = (
    initial.Kernels
    + [jacobi_loop]
    + [h5]
)

print("\n===== CONVERGENCE CONTROL =====")
print("Maximum iterations:", n_jacobi)
print("RMS tolerance: 1e-10")
print("Loop components:", len(jacobi_loop.components))

OPSC(algorithm, OPS_V2=True)






print("\nCode generation completed.")

# Numerical parameters for the periodic Poisson test
from opensbli.utilities.helperfunctions import (
    substitute_simulation_parameters
)

simulation_parameters = {
    "block0np0": "32",
    "block0np1": "32",
    "Delta0block0": "6.283185307179586/block0np0",
    "Delta1block0": "6.283185307179586/block0np1"
}

substitute_simulation_parameters(
    simulation_parameters.keys(),
    simulation_parameters.values()
)

print("\nSimulation parameters configured.")
