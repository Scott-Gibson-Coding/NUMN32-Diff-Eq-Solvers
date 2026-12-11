### Solvers for partial differential equations

import numpy as np
import scipy.sparse as sparse_sp
import scipy.sparse.linalg as sparse_spla
import matplotlib.pyplot as plt

from ivp import *
from bvp import *

### Diffusion Solvers

class DiffusionSolver(ExplicitEuler):
    # Generic diffusion solver, using explicit euler
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

class CrankNicolson(TrapezoidalEuler):
    # Generic diffusion solver, using the trapezoidal rule
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

def solve_diffusion(g, Nx=20, Nt=500, T=1, Method=DiffusionSolver):
    """
    Solves the diffusion PDE using homogenous Dirichlet conditions on both sides, and
    over domain x in [0, 1]. Steps using Explicit Euler over time [0, T].

    u_t = u_xx
    u(t, 0) = u(t, 1) = 0 (Dirichlet)
    u(0, x) = g(x)

    Note: g(x) should equal 0 at both ends.

    Inputs:
        g: function x -> float
        Nx: Subdivisions of the x axis
        Nt: Subdivisions of time
        T: Endpoint of the time interval
    
    Outputs:
        x_grid: np.array (Nx+2,) X grid discretization including endpoints
        t_grid: np.array (Nt+1,) Solver time grid discretization including initial value
        U: Solution: np.array (Nt+1, Nx+2)
    """

    D0 = Dirichlet(0)
    dx, x_grid, A, _ = FDMd2dx2(1, D0, D0, Nx)
    U0 = g(x_grid)

    ivp = LTE(0, T, U0, A/(dx**2))
    solver = Method(ivp=ivp, N=Nt)

    U = solver.integrate()
    dt = solver.grid[1] - solver.grid[0]
    t_grid = solver.grid

    print("Scaling constant (<1/2):", dt / (dx**2))

    x_grid = np.concat([np.array([0]), x_grid, np.array([1])])
    t_grid = t_grid
    U = np.hstack([np.zeros_like(t_grid).reshape(-1, 1), U, np.zeros_like(t_grid).reshape(-1, 1)])

    return x_grid, t_grid, U


### Convection-Diffusion Solvers

class ConvDiffSolver(TrapezoidalEuler):
    # Generic diffusion solver, using the trapezoidal rule
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

def solve_conv_diffusion(
        g, a, d,
        Nx=100, Nt=100, T=1, Method=ConvDiffSolver, 
        bc_left = Dirichlet(0), bc_right = Dirichlet(0),
    ):
    """
    Solves the convection-diffusion PDE using homogenous Dirichlet conditions on both sides, and
    over domain x in [0, 1]. Steps using Trapezoidal rule over time [0, T].

    u_t = u_xx
    u(t, 0) = u(t, 1) = 0 (Dirichlet)
    u(0, x) = g(x)

    Note: g(x) should equal 0 at both ends.

    Inputs:
        g: function x -> float
        a: float Const for dx (convection)
        d: float Const for dx^2 (diffusion)
        Nx: Subdivisions of the x axis
        Nt: Subdivisions of time
        T: Endpoint of the time interval
    
    Outputs:
        x_grid: np.array (Nx+2,) X grid discretization including endpoints
        t_grid: np.array (Nt+1,) Solver time grid discretization including initial value
        U: Solution: np.array (Nt+1, Nx+2)
    """

    _, _, A_dx, _ = FDMddx(1, bc_left, bc_right, Nx)
    dx, x_grid, A_dx2, _ = FDMd2dx2(1, bc_left, bc_right, Nx)
    U0 = g(x_grid)

    A_dx = A_dx / (2*dx)
    A_dx2 = A_dx2 / (dx**2)
    system = d*A_dx2 - a*A_dx

    ivp = LTE(0, T, U0, system)
    solver = Method(ivp=ivp, N=Nt)

    U = solver.integrate()
    t_grid = solver.grid

    x_grid = np.concat([np.array([0]), x_grid, np.array([1])])
    t_grid = t_grid
    U = np.hstack([np.zeros_like(t_grid).reshape(-1, 1), U, np.zeros_like(t_grid).reshape(-1, 1)])

    return x_grid, t_grid, U
