# Project 2 - Boundary Value Problems

# The Runge-Kutta RK4 method

import time as time
import numpy as np
import scipy.sparse.linalg as sparse_spla
import scipy.integrate as si
import matplotlib.pyplot as plt

from ivp import *
from plot import setup_plot
from utility import rms_norm

from bvp import *


def y_sin_cos(x):
    # Sample real solution of `y` using sin and cos
    return 4*np.sin(x/2) + 2*np.cos(x)


def y_sin_cos_pp(x):
    # Sin/Cos second derivative
    return -1 * np.sin(x/2) - 2*np.cos(x)

# Simple Linear 2 point Boundary Value Problem


def test_bvp_both_dirichlet():
    """
    ## Scenario

    Test that homogenous dirichlet conditions can approximate a known function.
    """

    y, ypp = y_sin_cos, y_sin_cos_pp

    L = 2*np.pi
    N = 50
    bc_left = Dirichlet(2)
    bc_right = Dirichlet(2)
    dx, grid, A, BCcorr = FDMd2dx2(L, bc_left, bc_right, N)
    RHS = dx**2 * ypp(grid) - BCcorr
    u = sparse_spla.spsolve(A, RHS)

    fig, ax = setup_plot(
        title="Sin/Cos - Homogenous Dirichlet",
        xlabel="x",
        ylabel="y",
    )

    # Draw real solution
    x = np.linspace(0, L, 100)
    y = np.array(y(x))

    ax.plot(x, y, color="green", label="Real solution", alpha=0.5)
    ax.plot(
        np.concat([np.array([0]), grid, np.array([L])]),
        np.concat([np.array([bc_left.value]), u, np.array([bc_right.value])]),
        color="orange", label=f"FDM | Dir-Dir | {N=}", linestyle="--", alpha=0.9,
    )

    ax.legend(loc="upper right")
    plt.show()


def test_bvp_both_dirichlet_convergence():
    """
    ## Scenario

    Test that homogenous dirichlet conditions have error convergence of O(h^2)
    """

    y, ypp = y_sin_cos, y_sin_cos_pp

    fig, ax = setup_plot(
        title="Sin/Cos - Homogenous Dirichlet - Global Error",
        xlabel="h",
        ylabel="error (RMS)",
    )

    L = 2*np.pi
    Ns = 2**np.arange(1, 16)
    bc_left = Dirichlet(2)
    bc_right = Dirichlet(2)

    hs = []
    errs = []
    for N in Ns:
        # Solve using FDM
        dx, grid, A, BCcorr = FDMd2dx2(L, bc_left, bc_right, N)
        RHS = dx**2 * ypp(grid) - BCcorr
        u = sparse_spla.spsolve(A, RHS)

        # Real solution
        y_sol = np.array(y(grid))

        # Global error (RMS)
        hs.append(dx)
        errs.append(rms_norm(u - y_sol, np.array([N])))

    # Plot errors
    ax.loglog(hs, errs, "o-", label="Solution Errors")

    # Plot comparison line
    offset = 1.5
    ref_line = offset * errs[0] * (hs / hs[0]) ** (2)
    ax.loglog(hs, ref_line, "--",
              label=r"$\mathcal{O}(\mu^2)$", color="orange")

    ax.legend(loc="upper right")
    plt.show()


def test_bvp_mixed_dir_neu():
    """
    ## Scenario

    Test that mixed dirichlet (left) neumann (right) conditions can approximate a known function.
    """
    # TODO Mixed dir/neu fails, plot is incorrect.

    y, ypp = y_sin_cos, y_sin_cos_pp

    L = 2*np.pi
    N = 50

    fig, ax = setup_plot(
        title="Sin/Cos - Mixed Dirichlet/Neumann\nApprox offset slightly to avoid overlap",
        xlabel="x",
        ylabel="y",
    )

    # Draw real solution (we will slightly offset the dir-neu solutions)
    x = np.linspace(0, L, 100)
    y = np.array(y(x))
    ax.plot(x, y, color="green", label="Real solution", alpha=0.5)

    # Solve with Neumann (right)
    dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(2), Neumann(-2), N)
    RHS = dx**2 * ypp(grid) - BCcorr
    u = sparse_spla.spsolve(A, RHS)

    ax.plot(
        grid, u+0.02,
        color="orange", label=f"FDM | Dir-Neu | {N=}", linestyle="--", alpha=0.9,
    )

    # Solve with Neumann (left)
    dx, grid, A, BCcorr = FDMd2dx2(L, Neumann(2), Dirichlet(2), N)
    RHS = dx**2 * ypp(grid) - BCcorr
    u = sparse_spla.spsolve(A, RHS)

    ax.plot(
        grid, u-0.02,
        color="red", label=f"FDM | Neu-Dir | {N=}", linestyle="--", alpha=0.4,
    )

    ax.legend(loc="upper right")
    plt.show()


def test_bvp_mixed_dir_neu_convergence():
    """
    ## Scenario

    Graph 1: Plot error from mixed dir-neu conditions (left/right)
    Graph 2: Plot error from mixed neu-dir conditions (left/right)
    """
    # TODO Mixed dir/neu fails, errors are consistently terrible.

    y, ypp = y_sin_cos, y_sin_cos_pp

    fig, ax = setup_plot(
        title="Sin/Cos - Mixed Dirichlet/Neumann - Global Error",
        xlabel="h",
        ylabel="error (RMS)",
    )

    L = 2*np.pi
    Ns = 2**np.arange(1, 16)

    dir_neu_hs = []
    dir_neu_errs = []
    neu_dir_hs = []
    neu_dir_errs = []
    for N in Ns:
        # Solve Dir-Neu using FDM
        dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(2), Neumann(-2), N)
        RHS = dx**2 * ypp(grid) - BCcorr
        u_neu_right = sparse_spla.spsolve(A, RHS)

        # Compute global error (RMS)
        y_sol = np.array(y(grid))
        dir_neu_hs.append(dx)
        dir_neu_errs.append(rms_norm(u_neu_right - y_sol, np.array([N])))

        # Solve Neu-Dir using FDM
        dx, grid, A, BCcorr = FDMd2dx2(L, Neumann(2), Dirichlet(2), N)
        RHS = dx**2 * ypp(grid) - BCcorr
        u_neu_left = sparse_spla.spsolve(A, RHS)

        # Compute global error (RMS)
        y_sol = np.array(y(grid))
        neu_dir_hs.append(dx)
        neu_dir_errs.append(rms_norm(u_neu_left - y_sol, np.array([N])))

    # Plot errors
    ax.loglog(dir_neu_hs, np.array(dir_neu_errs) * 1.05, "o-",
              label="Solution Errors - Neumann (right)", alpha=0.4)
    ax.loglog(neu_dir_hs, np.array(neu_dir_errs) * 0.95, "o-",
              label="Solution Errors - Neumann (left)", alpha=0.4)

    # Plot comparison line
    offset = 1.2
    ref_line = offset * neu_dir_errs[1] * (neu_dir_hs / neu_dir_hs[1]) ** (2)
    ax.loglog(neu_dir_hs, ref_line, "--",
              label=r"$\mathcal{O}(\mu^2)$", color="orange")

    ax.legend(loc="upper right")
    plt.show()


# The Beam Equation

def test_beam_equation():
    L = 10
    E = 1.9e11
    def I(x): return 0.001 * (3 - 2*(np.cos(np.pi*x/L)**12))
    def q(_): return -50_000

    N = 999

    grid, M, Mu = solve_beam(N, L, E, I, q)

    fig, ax = setup_plot(
        title=f"Mu center deflection: {Mu[(N+1)//2]*1000:.8f} mm",
        xlabel=f"x (m)",
        ylabel=f"Deflection (mm)",
    )

    # Scale M by 1000 to plot y in millimeters
    ax.plot(grid, Mu*1000, color="green")

    plt.show()


# Sturm Liouville Problems

def test_simple_SL_reference():
    """
    ## Scenario

    Test for simplest case where p = 1, and q = 0

    Plot the first `k` eigenmodes from smallest magnitude eigenvalue. These will
    be plotted against their analytical solutions with a slight offset for visual
    clarity.
    """

    def p(x): return np.ones_like(x)
    def q(x): return np.zeros_like(x)
    N = 499
    k = 3

    # TODO Should have a utility method for getting the approximation at the left/right side
    # of the grid for the point if we're using Neumann.
    bc_left = Dirichlet(0)
    bc_right = Neumann(0)

    E, V, dx, grid, A, BCcorr = fdm_sturm_liouville(
        N, k, bc_left, bc_right, p, q)
    grid = np.concat([np.array([0]), grid, np.array([1])])

    fig, ax = setup_plot(
        title="y'' = y - Sturm Liouville Test Eigenvalue Approximations",
        xlabel="x",
        ylabel="y",
    )

    for i in range(k):
        e = E[i]
        v = V[:, i]

        # Rescale e to 1 using the infinity norm
        vn = np.max(np.abs(v))
        v /= vn

        # Enforce positive slope at the left boundary to help align with the real solutions
        if v[1] < 0:
            v *= -1

        alpha = 0.8 - 0.4*i/k
        blueish = 80 + 120*i/k
        color = (0.12, 0.80, blueish / 255, alpha)

        # Use double backwards differences to get an approx for the right value
        vr = (4*v[-1] - v[-2]) / 3

        v = np.concat([np.array([0]), v, np.array([vr])])
        ax.plot(grid, v, color=color, label=f"{e:.3f}")

    for i in range(1, k+1):
        off = -0.005
        e = -1/4*((2*i-1)**2)*(np.pi**2)
        y = np.sin((2*i-1)/2*np.pi*grid)

        alpha = max(0.8 - 0.75*i/k, 0.2)
        greenish = 20 + 120*i/k
        color = (0.85, greenish/255, 0.76, alpha)

        ax.plot(grid+off, y, color=color, label=f"True: {e:.3f}")

    ax.legend(loc="center right")
    plt.show()


def test_simple_SL_error_convergence():
    """
    ## Scenario

    Test for simplest case where p = 1, and q = 0

    Plot the error decreasing with dx for the first three eigenvalues vs N. Also provide the
    eigenvalues for N=499 specifically, along with the value of dx.
    """

    def get_real_eigs(k: int = 3):
        i = np.arange(1, k+1)
        return -1/4*((2*i-1)**2)*(np.pi**2)

    def p(x): return np.ones_like(x)
    def q(x): return np.zeros_like(x)

    bc_left = Dirichlet(0)
    bc_right = Neumann(0)

    E_499, V_499, dx_499, _, _, _ = fdm_sturm_liouville(
        499, 3, bc_left, bc_right, p, q)

    title = f"y'' = y - Sturm Liouville Eigenvalue (3) Error\n" + \
        f"[N = 499] Eigs = {", ".join([str(x) for x in np.round(E_499, 8)])}\n" + \
        f"[N = 499] dx = {dx_499:.6e}\n"
    fig, ax = setup_plot(
        title=title,
        xlabel="dx",
        ylabel="error",
    )

    Ns = 2**np.arange(2, 12)
    k = 3

    E_true = get_real_eigs(k=3)
    dxs = []
    errs = []
    for N in Ns:
        E, V, dx, _, _, _ = fdm_sturm_liouville(N, k, bc_left, bc_right, p, q)
        dxs.append(dx)
        errs.append(np.linalg.norm(E - E_true))

    ax.loglog(dxs, errs, label="Error of first three eigenvalues")

    # Plot comparison line
    offset = 1.5
    ref_line = offset * errs[0] * (dxs / dxs[0]) ** (2)
    ax.loglog(dxs, ref_line, "--",
              label=r"$\mathcal{O}(\mu^2)$", color="orange")

    ax.legend(loc="upper right")
    plt.show()


# The Schrödinger Equation

def test_simple_schro(N: int = 49, k: int = 3, V: function = lambda x: np.zeros_like(x)):
    """
    ## Scenario
    """

    E_vals, Psi, dx, grid = schrodinger(N, k, V)
    grid = np.concat([np.array([0]), grid, np.array([1])])

    # Setup plots
    fig1, ax1 = setup_plot(
        title="Wave Functions",
        xlabel="x",
        ylabel="ψ",
    )
    fig2, ax2 = setup_plot(
        title="Probability Densities",
        xlabel="x",
        ylabel=r"$|ψ|^2$",
    )

    # Plot x vs psi

    C = np.sqrt(N)*8
    D = N*12

    ax2.plot(grid, V(grid), color="purple",
             alpha=0.7, label="Potential Energy")

    for i in range(k):
        E = -E_vals[i]

        E_line = np.ones_like(grid) * E
        y = np.concat([np.array([0]), Psi[:, i], np.array([0])])

        # Plot a horizontal line for the "energy level"
        ax1.plot(grid, E_line, linestyle="--",
                 color="gray", alpha=0.7, label=f"{E:.3f}")
        ax2.plot(grid, E_line, linestyle="--",
                 color="gray", alpha=0.7, label=f"{E:.3f}")

        # Plot the actual eigenmode
        ax1.plot(grid, np.sign(y[1])*C*(y) + E, label=f"psi + {E:.3f}")
        ax2.plot(grid, D*(y**2) + E, label=f"psi^2 + {E:.3f}")

    fig1.legend(loc="upper right")
    fig2.legend(loc="upper right")
    plt.show()


def test_schro_5_3_a():
    def fn_a(x):
        return 700 * (0.5 - np.abs(x - 0.5))

    test_simple_schro(N=2500, k=7, V=fn_a)


def test_schro_5_3_b():
    def fn_b(x):
        return 800 * (np.sin(np.pi*x)**2)

    test_simple_schro(N=2500, k=8, V=fn_b)


def test_schro_3_wave():
    # Note: Created three isolated wells, but it seems the tunneling phenomena did not
    # create triplets as expected. It seems the problem could be that the wells are not
    # equal in size.
    def fn_c(x):
        return 2500 * (np.sin(2*np.pi*x)**2)

    test_simple_schro(N=1000, k=6, V=fn_c)


def test_schro_4_wave():
    # Note: Created three isolated wells, but it seems the tunneling phenomena did not
    # create triplets as expected. It seems the problem could be that the wells are not
    # equal in size.
    def fn_d(x):
        return 2400 * (np.cos(3*np.pi*x)**2)

    test_simple_schro(N=1200, k=6, V=fn_d)
