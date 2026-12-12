### Project 3 - Partial Differential Equations (Parabolic / Hyperbolic)

import time as time
import numpy as np
import scipy.sparse.linalg as sparse_spla
import scipy.integrate as si
import matplotlib.pyplot as plt

from plot import setup_plot, decorate_axis
from utility import rms_norm

from ivp import *
from bvp import *
from pde import *


### Section 2. The diffusion equation
#       u_t = u_xx
def test_simple_diffusion(Nx = 20, Nt = 512, T = 0.4, Method=DiffusionSolver):
    """
    ## Scenario

    Test that the diffusion solver works on a simple initial condition.
    """

    g = lambda x: x**0.7*(1-x)**1.9

    x_grid, t_grid, U = solve_diffusion(g=g, Nx=Nx, Nt=Nt, T=T, Method=Method)

    [TT, XX] = np.meshgrid(t_grid, x_grid)

    # Setup plot
    cmap = plt.colormaps["viridis"]
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.view_init(90, 270, 0)

    func_g = r"$g(x) = x^{0.7}(1-x)^{1.9}$"
    title = f"Diffusion of {func_g} over {round(T, 2)} seconds\nNx = {Nx}, Nt = {Nt}"
    decorate_axis(
        ax,
        title=title,
        xlabel="Time",
        ylabel="X",
        zlabel="Temp",
    )

    Z = U.T
    surface = ax.plot_surface(TT, XX, Z, cmap=cmap)
    fig.colorbar(surface)

    plt.show()

def test_simple_diffusion_unstable():
    """
    ## Scenario

    Test the simple diffusion again, but with an unstable timestep.
    """

    test_simple_diffusion(Nx=20, Nt=350, T=0.4) # Stable curve
    test_simple_diffusion(Nx=20, Nt=347, T=0.4) # Blows up when the values get too low
    test_simple_diffusion(Nx=20, Nt=340, T=0.4) # Blows up towards positive infinity

def test_simple_diffusion_trapezoidal():
    """
    ## Scenario

    Test the simple diffusion again, using the Crank-Nicolson (trapezoidal) method.
    """
    
    test_simple_diffusion(Nx = 1000, Nt = 100, T = 0.4, Method=CrankNicolson)


### Section 3. The convection-diffusion equation
#       u_t + a*u_x = d*u_xx

def test_conv_diff_3_3():
    """
    ## Scenario

    Test the convection-diffusion solver with:
        [a = 0, d = 1]
        [a = 1, d = 0.1]
        [a = -1, d = 0.1]
        [a = 0.7, d = 0.025]
        [a = 0.5, d = 0]
    """

    g = lambda x: np.exp(-100*(x - 0.5)**2)
    Nx, Nt, T = 50, 80, 4
    Method = ConvDiffSolver

    conds = [[0, 1], [1, 0.1], [-1, 0.1], [0.7, 0.025], [0.5, 0]]
    for [a, d] in conds:
        x_grid, t_grid, U = solve_conv_diffusion(
            g, a, d, Nx, Nt, T, Method,
        )

        [TT, XX] = np.meshgrid(t_grid, x_grid)

        # Setup plot
        cmap = plt.colormaps["viridis"]
        fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
        ax.view_init(90, 270, 0)

        func_g = r"$g(x) = e^{-100(x-0.5)^2}$"
        title = f"ConvDiff of {func_g} over {round(T, 2)} seconds\na = {a}, d={d}, Nx = {Nx}, Nt = {Nt}"
        decorate_axis(
            ax,
            title=title,
            xlabel="Time",
            ylabel="X",
            zlabel="Temp",
        )

        Z = U.T
        surface = ax.plot_surface(TT, XX, Z, cmap=cmap)
        fig.colorbar(surface)

        plt.show()

def test_conv_diff_3_3_cont():
    """
    ## Scenario

    New function, sine wave.

    Test the convection-diffusion solver with:
        [a = 0, d = 1]
        [a = 1, d = 0.1]
        [a = -1, d = 0.1]
        [a = 0.7, d = 0.025]
        [a = 0.5, d = 0]
    """

    g = lambda x: x**0.42*(1-x)**1.7
    Nx, Nt, T = 100, 200, 4
    Method = ConvDiffSolver

    conds = [[-0.7, 0.2, 0.5], [2, 0.2, 0.5], [0.5, 0, 3]]
    for [a, d, t] in conds:
        x_grid, t_grid, U = solve_conv_diffusion(
            g, a, d, Nx, Nt, t, Method,
        )

        [TT, XX] = np.meshgrid(t_grid, x_grid)

        # Setup plot
        cmap = plt.colormaps["viridis"]
        fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
        ax.view_init(90, 270, 0)

        func_g = r"$g(x) = sin(2\pi x)$"
        title = f"ConvDiff of {func_g} over {round(T, 2)} seconds\na = {a}, d={d}, Nx = {Nx}, Nt = {Nt}"
        decorate_axis(
            ax,
            title=title,
            xlabel="Time",
            ylabel="X",
            zlabel="Temp",
        )

        Z = U.T
        surface = ax.plot_surface(TT, XX, Z, cmap=cmap)
        fig.colorbar(surface)

        plt.show()
    

### Section 4. The advection equation
#       u_t + a*u_x = 0


### Section 5. The viscous Burgers' equation
#       u_t + uu_x = d*u_xx
