### Solvers for partial differential equations

import numpy as np
import scipy.sparse as sparse_sp
import scipy.sparse.linalg as sparse_spla
import matplotlib.pyplot as plt

from ivp import *
from bvp import *
from utility import rms_norm

### Diffusion Solvers

class DiffusionSolver(ExplicitEuler):
    # Generic diffusion solver, using explicit euler
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        u_next = un + self.h * self.ivp.f(tn, un)
        return u_next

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

    u_t + a*u_x = d*u_xx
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

### Advection Solvers

# Lax-Wendroff Update Function
def lax_wen_update(U, a, dt, dx):
    """
    Inputs:
        U: np.array The previous step solution
        a: float Advection constant
        dt: float Time step
        dx: float Spatial step
    
    Outputs:
        U_next: np.array U.shape
    """
    
    amu = a*dt/dx
    return amu/2*(1+amu)*np.roll(U,1) + (1 - amu**2)*U - amu/2*(1-amu)*np.roll(U,-1)

# Lax-Wendroff Solver
class LaxWendroff(Solver):
    def __init__(self, ivp, a, Nt, Nx):
        super().__init__(ivp, Nt)
        self.adv_const = a # Advection constant from the pde
        self.dx = 1 / Nx # Spatial discretization size
        self.RMS = np.zeros_like(self.grid)

    def step(self, tn, un):
        a = self.adv_const
        dt = self.h
        dx = self.dx
        return lax_wen_update(un, a, dt, dx)

    def integrate(self):
        solution = self.check_solved()
        if solution is not None:
            return solution
        
        self.us[0,:] = self.u
        self.RMS[0] = rms_norm(self.u, self.u.shape)
        for i in range(self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1,:] = self.u
            self.RMS[i+1] = rms_norm(self.u, self.u.shape)
        
        self.solved = True
        return self.us

def solve_advection(
        g, a,
        Nx=100, Nt=100, T=1,
    ):
    """
    Solves the advection PDE using periodic boundary conditions on both sides, and
    over domain x in [0, 1].

    u_t + a*u_x = 0
    u(t, 0) = u(t, 1) (Periodic)
    u(0, x) = g(x)

    Note: g(0) = g(1), and g'(0) = g'(1) should be satisfied.

    Inputs:
        g: function x -> float
        a: float Const for dx (advection)
        Nx: Subdivisions of the x axis
        Nt: Subdivisions of time
        T: Endpoint of the time interval
    
    Outputs:
        x_grid: np.array (Nx+1,) X grid discretization including endpoints
        t_grid: np.array (Nt+1,) Solver time grid discretization including initial value
        U: Solution: np.array (Nt+1, Nx+1)
        RMS: np.array(Nt+1,) Values of the RMS norm of the solutions at each time step
    """

    dx = 1 / Nx
    x_grid = np.linspace(0, 1-dx, Nx)
    U0 = g(x_grid)

    ivp = IVP(0, T, U0)
    solver = LaxWendroff(ivp=ivp, a=a, Nt=Nt, Nx=Nx)

    U = solver.integrate()
    t_grid = solver.grid

    x_grid = np.concat([x_grid, np.array([1])])
    t_grid = t_grid
    U = np.hstack([U, U[:,0].reshape(-1, 1)])

    dx = x_grid[1] - x_grid[0]
    dt = t_grid[1] - t_grid[0]
    print(f"CFL Condition: {round(abs(a)*dt/dx, 4)} (<1)")

    return x_grid, t_grid, U, solver.RMS


### Viscous Burgers' Solvers

def LW(dt, dx, U_minus, U, U_plus):
    """
    ## Description

    Computes the second order approximation using the Lax-Wendroff discretization
    of the next time step. Expects the caller to pass U_{i-1} and U_{i+1} to avoid
    making assumptions about boundary conditions.

    Inputs:
        dt: float Temporal discretization step
        dx: float Spatial discretization step
        U_minus: np.array(U.shape)
        U: np.array() Determined by the spatial discretization
        U_plus: np.array(U.shape)

    Outputs:
        U_next: np.array(U.shape) The next step approximation of U.
    """

    u = U
    u_x = (U_plus - U_minus)/(2*dx)
    u_xx = (U_plus - 2*U + U_minus)/(dx**2)

    u_t = -u*u_x
    u_tt = 2*u*(u_x**2) + (u**2)*u_xx

    return u + dt*u_t + (dt**2)/2*u_tt

class ViscousBurgersSolver(Solver):
    """
    Solver for the Viscous Burgers nonlinear PDE. Uses an explicit method,
    the Lax-Wendroff discretization to solve the nonlinear u_t = -uu_x,
    then uses the Implicit trapezoidal rule to solve the remaining stiff
    diffusion pde u_t = du_xx
    """

    def __init__(self, ivp, Nt, d, dx, T_dx):
        super().__init__(ivp, Nt)
        self.d = d      # Diffusion coefficient
        self.dx = dx    # Spatial discretization size
        self.T_dx = T_dx # Second order toeplitz approx matrix

        # Compute reusable LU decomp of LHS
        dt = self.h
        A = self.T_dx
        I = sparse_sp.eye(A.shape[0], format="csc")
        # Store (lu, piv) to pass to scipy lu_solve
        self.lu_piv = sparse_spla.splu((I - d*dt/2*A).tocsc())
        self.RHS_mat = (I + d*dt/2*A).tocsc()

    def _rotate_un(self, U):
        # Computes and returns U_minus, U, U_plus
        return np.roll(U, 1), U, np.roll(U, -1)

    def step(self, tn, un):
        dx = self.dx
        dt = self.h

        # Approx solution for inviscid Burgers
        inv_U = LW(dt, dx, *self._rotate_un(un))

        RHS = self.RHS_mat @ inv_U
        return self.lu_piv.solve(RHS)

    def integrate(self):
        solution = self.check_solved()
        if solution is not None:
            return solution

        self.us[0,:] = self.u
        for i in range(self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1,:] = self.u

        self.solved = True
        return self.us

def solve_burgers(
        g, d,
        Nx=100, Nt=100, T=1,
    ):
    """
    Solves the viscous Burgers' PDE using periodic boundary conditions on both sides, and
    over domain x in [0, 1].

    u_t + uu_x = du_xx
    u(t, 0) = u(t, 1) (Periodic)
    u(0, x) = g(x)

    Note: g(0) = g(1), and g'(0) = g'(1) should be satisfied.

    Inputs:
        g: function x -> float
        d: float Diffusion constant
        Nx: Subdivisions of the x axis
        Nt: Subdivisions of time
        T: Endpoint of the time interval
    
    Outputs:
        x_grid: np.array (Nx+1,) X grid discretization including endpoints
        t_grid: np.array (Nt+1,) Solver time grid discretization including initial value
        U: Solution: np.array (Nt+1, Nx+1)
    """

    dx = 1 / Nx
    x_grid = np.linspace(0, 1-dx, Nx)
    U0 = g(x_grid)

    diag = np.ones(Nx) * -2
    off_diag = np.ones(Nx-1)
    T_dx = sparse_sp.diags_array(
        [off_diag, diag, off_diag], offsets=[-1, 0, 1],
        shape=(Nx, Nx), format="csr",
    )
    T_dx[0, -1] = 1
    T_dx[-1, 0] = 1

    ivp = IVP(0, T, U0)
    solver = ViscousBurgersSolver(ivp=ivp, Nt=Nt, d=d, dx=dx, T_dx=T_dx/(dx**2))

    U = solver.integrate()
    t_grid = solver.grid

    x_grid = np.concat([x_grid, np.array([1])])
    t_grid = t_grid
    U = np.hstack([U, U[:,0].reshape(-1, 1)])

    return x_grid, t_grid, U
