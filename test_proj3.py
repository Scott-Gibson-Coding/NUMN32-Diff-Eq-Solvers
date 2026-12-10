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
def test_simple_diffusion():
    """
    ## Scenario

    Test that the diffusion solver works on a simple initial
    condition g(x) = sin(2*pi*x)
    """

    g = lambda x: x**0.7*(1-x)**1.9
    Nx, Nt, T = 20, 512, 0.4

    x_grid, t_grid, U = solve_diffusion(g=g, Nx=Nx, Nt=Nt, T=T)

    [TT, XX] = np.meshgrid(t_grid, x_grid)

    # Setup plot
    cmap = plt.colormaps["viridis"]
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.view_init(90, 270, 0)

    func_g = r"$g(x) = 2 \pi x$"
    title = f"Diffusion of {func_g} over {round(T, 2)} seconds"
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

    print(np.min(U), np.max(U))

    plt.show()


### Section 3. The convection-diffusion equation
#       u_t + a*u_x = d*u_xx


### Section 4. The advection equation
#       u_t + a*u_x = 0


### Section 5. The viscous Burgers' equation
#       u_t + uu_x = d*u_xx
