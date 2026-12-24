import numpy as np
import numpy.typing as np_T
import scipy.sparse as sparse_sp
import scipy.sparse.linalg as sparse_spla


# Type annotations

MatrixLike = np_T.NDArray | sparse_sp.sparray


### BOUNDARY CONDITIONS ###


class BC():
    """
    ## Description

    Boundary condition class. Stores a value and some functions to help update the
    different values needed for the second derivative discretization. For instance,
    grid offsets off the boundary, and updates to the coefficient matrix `A` and
    BC correction vector `BCcorr`.
    """

    def __init__(self, value: float):
        self.value = value

    def _check_dir(self, dir: str):
        """Specify the allowed direction literals."""

        if dir not in ["left", "right"]:
            raise ValueError(f"Invalid boundary condition direction, {dir=}.")

    def get_offset(self):
        """Return in units of `dx` the offset from the boundary node."""

        raise NotImplementedError("Expect boundary conditions to modify this")

    def update(self, dx: float, A: MatrixLike, BCcorr: np_T.NDArray, dir: str):
        """
        Pass dx, A and BCcorr with a direction. The values at the boundary of A and
        BCcorr will be updated by reference, then returned at the end of the function.

        BCcorr satisfies the following equation:

        `Au = dx^2 f - BCcorr`

        Inputs:
            dx: float interval size of points in the grid
            A: sparse array (N x N) Coefficient matrix
            BCcorr: np.array (N,) Boundary value correction terms
            dir: "left" | "right" Side of the boundary to place the condition.

        Outputs:
            A: sparse array (N x N)
            BCcorr: np.array (N,)
        """
        raise NotImplementedError("Expect boundary conditions to modify this")

    def SL_update(
        self,
        p: function,
        q: function,
        dx: float,
        grid: np_T.NDArray0,
        A: MatrixLike,
        BCcorr: np_T.NDArray,
        dir: str,
    ):
        """
        Temporary function, similar to regular update but for Sturm Liouville solver.

        Note: Assumes Homogenous boundary conditions, so self.value is unused.

        Inputs:
            p, q: functions from SL
            dx: float interval size of points in the grid
            grid: np.array (N,) Discretized interval
            A: sparse array (N x N) Coefficient matrix
            BCcorr: np.array (N,) Boundary value correction terms
            dir: "left" | "right" Side of the boundary to place the condition.

        Outputs:
            A: sparse array (N x N)
            BCcorr: np.array (N,)
        """
        raise NotImplementedError("Expect boundary conditions to modify this")


class Dirichlet(BC):
    """
    Dirichlet boundary condition: `Dirichlet(3) --> y(x) = 3`
    """

    def __init__(self, value):
        super().__init__(value)

    def get_offset(self):
        return 1

    def update(self, dx, A, BCcorr, dir):
        self._check_dir(dir)

        match dir:
            case "left":
                BCcorr[0] = self.value
            case "right":
                BCcorr[-1] = self.value

        return A, BCcorr

    def SL_update(self, p, q, dx, grid, A, BCcorr, dir):
        # No needed modifications to A
        return A, BCcorr


class Neumann(BC):
    """
    Neumann boundary condition: `Neumann(3) --> y'(x) = 3`

    Using method 2 from the lecture notes, maintaining matrix A symmetry.
    """

    def __init__(self, value):
        super().__init__(value)

    def get_offset(self):
        return 1/2

    def update(self, dx, A, BCcorr, dir):
        self._check_dir(dir)

        match dir:
            case "left":
                BCcorr[0] = -dx*self.value
                A[0, 0] = A[0, 0] - 1
            case "right":
                BCcorr[-1] = dx*self.value
                A[-1, -1] = A[-1, -1] - 1

        return A, BCcorr

    def SL_update(self, p, q, dx, grid, A, BCcorr, dir):
        match dir:
            case "left":
                bad_elem = p(grid[0] - dx/2)/(dx**2)
                A[0, 0] = A[0, 0] + bad_elem
            case "right":
                bad_elem = p(grid[-1] + dx/2)/(dx**2)
                A[-1, -1] = A[-1, -1] + bad_elem

        return A, BCcorr


class Robin(BC):
    """
    Robin boundary condition: `Robin(a, b, 3) --> a*y(x) + b*y'(x) = 3`
    """

    # TODO Not implemented
    def __init__(self, a, b, value):
        super().__init__(value)
        self.a = a
        self.b = b


# Finite Difference Method Construction

# TODO Could be a good idea to have the 1/2*dx divided into the coefficient matrix A. This way,
# the caller does not need to manually multiply it into the RHS.
def FDMddx(L: float, BCleft: BC, BCright: BC, N: int = 100):
    """
    Compute the Finite Difference Method (FDM) discretization.

    ddx: d/dx

    `u |--> Au + BCcorr`

    of the differential operator `y'` on `x ∈ [0 , L]`, given the boundary conditions 
    BCleft at x = 0 and BCright at x = L, using N computational points.

    Inputs:
        L: float > 0
        BCleft: BC object (e.g. Dirichlet, Neumann)
        BCright: BC object (e.g. Dirichlet, Neumann)
        N: integer > 0

    Outputs:
        dx: float, grid spacing
        grid: np.array (N,) the computational points
        A: scipy.sparse matrix (N, N)
        BCcorr: np.array (N, 1) or (N,) containing boundary condition correction terms.
    """

    if L <= 0 or N <= 0:
        raise ValueError("Invalid length or discretization size")

    l_off = BCleft.get_offset()
    r_off = BCright.get_offset()

    # Compute grid spacing, and create grid
    dx = L / (N - 1 + l_off + r_off)
    grid = np.linspace(l_off*dx, L-r_off*dx, N)

    # Create A
    off_diag = np.ones(N-1)
    A = sparse_sp.diags_array(
        [-off_diag, off_diag], offsets=[-1, 1],
        shape=(N, N), format="csr",
    )

    # Create BCcorr
    BCcorr = np.zeros_like(grid)

    # TODO Shouldn't this be A, BCcorr = ...?
    BCleft.update(dx, A, BCcorr, "left")
    BCright.update(dx, A, BCcorr, "right")

    return dx, grid, A, BCcorr

# TODO Could be a good idea to have the 1/dx^2 divided into the coefficient matrix A. This way,
# the caller does not need to manually multiply it into the RHS.


def FDMd2dx2(L: float, BCleft: BC, BCright: BC, N: int = 100):
    """
    Compute the Finite Difference Method (FDM) discretization.

    d2dx2: d^2/dx^2

    `u |--> Au + BCcorr`

    of the differential operator `y''` on `x ∈ [0 , L]`, given the boundary conditions 
    BCleft at x = 0 and BCright at x = L, using N computational points.

    Inputs:
        L: float > 0
        BCleft: BC object (e.g. Dirichlet, Neumann)
        BCright: BC object (e.g. Dirichlet, Neumann)
        N: integer > 0

    Outputs:
        dx: float, grid spacing
        grid: np.array (N,) the computational points
        A: scipy.sparse matrix (N, N)
        BCcorr: np.array (N, 1) or (N,) containing boundary condition correction terms.
    """

    if L <= 0 or N <= 0:
        raise ValueError("Invalid length or discretization size")

    l_off = BCleft.get_offset()
    r_off = BCright.get_offset()

    # Compute grid spacing, and create grid
    dx = L / (N - 1 + l_off + r_off)
    grid = np.linspace(l_off*dx, L-r_off*dx, N)

    # Create A
    diag = np.ones(N) * -2
    off_diag = np.ones(N-1)
    A = sparse_sp.diags_array(
        [off_diag, diag, off_diag], offsets=[-1, 0, 1],
        shape=(N, N), format="csr",
    )

    # Create BCcorr
    BCcorr = np.zeros_like(grid)

    # TODO Shouldn't this be A, BCcorr = ...?
    BCleft.update(dx, A, BCcorr, "left")
    BCright.update(dx, A, BCcorr, "right")

    return dx, grid, A, BCcorr

# Beam Equation Solver


def solve_beam(
    N: int,
    L: float,
    E: float,
    I: function = lambda x: 0,
    q: function = lambda x: 0,
):
    """
    Solves the Beam Equation using finite differences, assumes Dirichlet conditions
    0 at both ends of the beam, simulating that the beam is supported at both ends.

    M'' = q(x)
    μ'' = M(x)/(EI)

    Inputs:
        N: int Discretization intervals
        L: float Length of beam (m)
        E: float Elasticity constant (N/m^2)
        I: function Moment of inertia, takes x as input, returns value (m^4)
        q: function Load density function, takes x as input, returns value (N/m)

    Outputs:
        grid: np.array (N,) Grid returned by the FDM setup method
        M: np.array (N,) Solution of M for each grid point.
        μ: np.array (N,) Solution of μ for each grid point.
    """

    def M_pp(x):
        return q(x)

    def Mu_pp(M, x):
        return M / (E * I(x))

    # Note: FDM setup shared between both methods
    D0 = Dirichlet(0)
    dx, grid, A, BCcorr = FDMd2dx2(L, D0, D0, N)

    # Solve for M
    M_RHS = dx**2 * M_pp(grid) - BCcorr
    M = sparse_spla.spsolve(A, M_RHS)

    # Solve for μ
    MU_RHS = dx**2 * Mu_pp(M, grid) - BCcorr
    Mu = sparse_spla.spsolve(A, MU_RHS)

    grid = np.concatenate((np.array([0]), grid, np.array([L])))
    M = np.concatenate((np.array([0]), M, np.array([0])))
    Mu = np.concatenate((np.array([0]), Mu, np.array([0])))

    return grid, M, Mu

# Sturm-Liouville Eigenvalue Solver


def fdm_sturm_liouville(
    N: int,
    k: int,
    BCleft: BC,
    BCright: BC,
    p: function = lambda x: 0,
    q: function = lambda x: 0,
):
    """
    Approximates eigenvalues for d/dx(p(x) y') + q(x)y = λy

    Evaluates over the interval [0, 1].
    Boundary conditions must be homogenous.

    Inputs:
        N: int Discretization intervals
        k: Number of eigenvalues to return, must be less than N-1
        bc_left: BC Left boundary condition
        bc_right: BC Right boundary condition
        p: function Must satisfy p(x) > 0
        q: function Must satisfy q(x) >= 0
    Outputs:
        E: np.array (k,) Eigenvalues
        V: np.array (N, k) Eigenvectors
        dx: float, grid spacing
        grid: np.array (N,) the computational points
        A: scipy.sparse matrix (N, N)
        BCcorr: np.array (N, 1) or (N,) containing boundary condition correction terms.
    """

    # Check boundary conditions
    if BCleft.value != 0 or BCright.value != 0:
        raise ValueError(
            "Boundary conditions passed to Sturm-Liouville must be homogenous.")

    dx, grid, A, BCcorr = FDMd2dx2(1, BCleft, BCright, N)

    subdiag = p(grid - dx/2)/(dx**2)
    supdiag = p(grid + dx/2)/(dx**2)
    diag = -(subdiag + supdiag) + q(grid)

    A = sparse_sp.diags_array(
        [subdiag[1:], diag, supdiag[:-1]], offsets=[-1, 0, 1],
        shape=(N, N), format="csr",
    )

    BCleft.SL_update(p, q, dx, grid, A, BCcorr, "left")
    BCright.SL_update(p, q, dx, grid, A, BCcorr, "right")

    E, V = sparse_spla.eigsh(A, k=k, which="SM")

    sorted_idx = np.argsort(np.abs(E))
    return E[sorted_idx], V[:, sorted_idx], dx, grid, A, BCcorr


# Schrödinger Equation (stationar) solver

def schrodinger(
    N: int,
    k: int,
    V: function = lambda x: 0,
):
    """
    Approximates eigenvalues for ψ'' - V(x)ψ = -Eψ

    Evaluates over the interval [0, 1] with Homogenous Dirichlet conditions.

    Inputs:
        N: int Discretization intervals
        k: Number of eigenvalues to return, must be less than N-1
        V: function One-dimensional potential energy function
    Outputs:
        E: np.array (k,) Eigenvalues
        V: np.array (N, k) Eigenvectors
        dx: float, grid spacing
        grid: np.array (N,) the computational points
    """

    BC0 = Dirichlet(0)
    def p(x): return np.ones_like(x)
    def q(x): return -1 * V(x)  # Negate V before passing to Sturm Liouville

    E_vals, Psi, dx, grid, _, _ = fdm_sturm_liouville(N, k, BC0, BC0, p, q)

    return E_vals, Psi, dx, grid
