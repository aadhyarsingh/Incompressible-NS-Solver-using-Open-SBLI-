# Incompressible Navier-Stokes Solver using OpenSBLI

## Overview

A two-dimensional incompressible Navier-Stokes solver
implemented using the OpenSBLI framework and the
pressure-Poisson equation.

The solver employs a fractional-step pressure projection
method and residual-controlled weighted Jacobi iteration.

## Numerical Method

- Second-order central finite differences
- Staggered velocity and pressure arrangement
- Explicit Euler time integration
- Weighted Jacobi pressure solver (omega = 2/3)
- Periodic boundary conditions
- Automatic OPS C++ code generation
- HDF5 simulation output

## Validation

The solver was validated using the two-dimensional
Taylor-Green vortex benchmark.

| Grid | Velocity error (%) | Pressure error (%) |
|------|--------------------|--------------------|
| 16 x 16 | 0.025554 | 2.079697 |
| 32 x 32 | 0.006398 | 0.522200 |
| 64 x 64 | 0.001586 | 0.128229 |

Observed convergence orders:

- Velocity: 2.0051
- Pressure: 2.0098
- Kinetic energy: 2.0052

All pressure solves converged to the prescribed
RMS residual tolerance of 1e-10.

## Grid Convergence

![Grid convergence](results/grid_convergence/grid_convergence.png)

## Taylor-Green Vortex

![Streamlines](results/taylor_green_64/taylor_green_streamlines.png)

## Requirements

- OpenSBLI
- OPS library
- Python
- SymPy
- NumPy
- Matplotlib
- h5py
- CMake
- C++ compiler
- HDF5

## Limitations

The implementation is currently restricted to
two-dimensional periodic flows, with first-order
temporal accuracy. Grid convergence was measured
at a fixed time step.

## Future Work

- Three-dimensional extension
- Higher-order time integration
- Faster pressure-Poisson solvers
- Additional boundary conditions
- Parallel performance validation

## Acknowledgements

This application builds upon the existing OpenSBLI
and OPS frameworks. The original framework developers
are credited for their numerical and code-generation
infrastructure.

OpenSBLI: https://github.com/opensbli/opensbli

OPS: https://github.com/OP-DSL/OPS
