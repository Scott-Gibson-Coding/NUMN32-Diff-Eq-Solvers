### Solvers for partial differential equations

import numpy as np
import scipy.sparse as sparse_sp
import scipy.sparse.linalg as sparse_spla
import matplotlib.pyplot as plt

from ivp import *
from bvp import *

### Diffusion Solvers

class DiffusionSolver(ExplicitEuler):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        return un + self.h * self.ivp.f(tn, un)

def solve_diffusion(g, Nx=20, Nt=500, T=1):
    """
    ## Description
    """

    D0 = Dirichlet(0)
    dx, x_grid, A, _ = FDMd2dx2(1, D0, D0, Nx)
    U0 = g(x_grid)

    ivp = LTE(0, T, U0, A/(dx**2))
    solver = DiffusionSolver(ivp=ivp, N=Nt)

    U = solver.integrate()
    dt = solver.grid[1] - solver.grid[0]
    t_grid = solver.grid

    print("Scaling constant (<1/2):", dt / (dx**2))

    x_grid = np.concat([np.array([0]), x_grid, np.array([1])])
    t_grid = t_grid
    U = np.hstack([np.zeros_like(t_grid).reshape(-1, 1), U, np.zeros_like(t_grid).reshape(-1, 1)])

    return x_grid, t_grid, U
