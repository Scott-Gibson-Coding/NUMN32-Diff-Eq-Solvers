import numpy as np
import numpy.typing as np_T
import scipy.linalg as sp_alg

from utility import get_error, check_literal, ErrorTypes


### IVP CLASSES ###


class IVP():
    """
    ## Description

    Stores the initial conditions and solution range [t0, T] for an ODE.
    """

    # Stores initial conditions, and ODE.
    def __init__(self, t0: float, T: float, y0: np_T.NDArray):
        zeros = np.array([2, 3, 4])
        self.t0 = t0    # Initial time
        self.T = T      # Total length
        self.y0 = y0    # Initial condition

    def f(self, t: float, y: np_T.NDArray):
        """
        ## Description

        Evaluate the vector field f(t, y).
        """

        raise NotImplementedError("Subclasses should implement this function!")

    def exact(self, t: float):
        """
        ## Description

        Return the exact solution y(t) if well defined.
        """

        raise NotImplementedError("Subclasses should implement this function!")


class LTE(IVP):
    """
    ## Description

    IVP defined for the Linear Test Equation (LTE). Stores a matrix `A`, though the scalar
    version is y' = λy, when A = [[λ]].
    """

    def __init__(self, t0: float, T: float, y0: np_T.NDArray, A: np_T.NDArray):
        super().__init__(t0, T, y0)
        self.A = A

    def f(self, t: float, y: np_T.NDArray):
        """
        ## Description

        Vector field: f(t, y) = Ay
        """

        return self.A @ y

    def exact(self, t: float):
        """
        ## Description

        Exact solution for LTE.
        """

        return sp_alg.expm(t*self.A) @ self.y0


class LotkaVolterra(IVP):
    """
    ## Description

    IVP for the Lotka-Volterra model. A nonstiff problem modelling population dynamics.

    x' = ax - bxy
    y' = cxy - dy
    """

    def __init__(self, t0: float, T: float, y0: np_T.NDArray, a: float, b: float, c: float, d: float):
        # Lotka-Volterra is R2 -> R2, so y0 should be a 2-vector
        super().__init__(t0, T, y0)
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def f(self, t: float, y: np_T.NDArray):
        """
        ## Description

        Evaluates the vector field.
        """

        a, b, c, d = self.a, self.b, self.c, self.d
        u0 = a*y[0] - b*y[0]*y[1]
        u1 = c*y[0]*y[1] - d*y[1]
        return np.array([u0, u1])

    def H(self, u: np_T.NDArray):
        """
        ## Description

        Evaluates function H(x, y) where (x, y) = u, which should remain constant.

        H(x, y) = cx + by - d log(x) - a log(y)
        """

        a, b, c, d = self.a, self.b, self.c, self.d
        x, y = u[0], u[1]
        return c*x + b*y - d*np.log(x) - a*np.log(y)


class VanderPol(IVP):
    """
    ## Description

    IVP for the Van der Pol problem. A stiff problem modelling an electric oscillator circuit.

    x' = y
    y' = µ(1 - x^2)*y - x
    """

    def __init__(self, t0, T, y0, mu):
        # Vanderpol is R2 -> R2, y0 should be a 2-vector
        super().__init__(t0, T, y0)
        self.mu = mu

    def f(self, t, y):
        """
        ## Description

        Evaluate vector field at y.
        """

        mu = self.mu
        u0 = y[1]
        u1 = mu*(1 - y[0]**2)*y[1] - y[0]
        return np.array([u0, u1])


### SOLVER CLASSES ###


class Solver():
    """
    ## Description

    Parent solver class. Given an IVP, discretization/tolerance, it exposes methods that
    should be overrided in a proper solver class to handle integrating through the entire
    solution, and performing individual steps.

    For an adaptive solver, we expect the solver to dynamically adjust the step size while
    integrating so that the local error stays near a constant "tolerance" throughout. To
    specify using an adaptive solver, don't specify the discretization `N`, it will be ignored,
    and specify instead `tol` and `adaptive=True`.

    If the problem has already been integrated, any future calls to integrate() will immediately
    return the computed solution without recomputing it. This is for efficiency and because we
    don't expose any functions to modify the problem after initializing the solver.
    """

    def __init__(self, ivp: IVP, Nt: int = 100, tol: float = 1e-4, adaptive: bool = False):
        self.ivp = ivp  # Initial value problem
        self.u = ivp.y0  # Current step approximation
        self.N = Nt  # Discretization intervals
        self.dt = (ivp.T - ivp.t0) / Nt  # Interval length for a fixed grid
        self.tol = tol  # Goal error tolerance
        self.adaptive = adaptive  # Set to False to ensure a fixed grid
        self.solved = False  # Dynamically set to True if the problem has already been integrated

        if not adaptive:
            # Fixed grid size
            self.grid = np.linspace(ivp.t0, ivp.T, Nt + 1)
            self.us = np.zeros((Nt+1, ivp.y0.shape[0]))
        else:
            # Adaptive grid size, populated during integration.
            # Note: At the end of integration, transform the grid and us into numpy arrays
            # matching how they'd behave in a non-adaptive solver.
            self.grid = []
            self.us = []

    def check_solved(self) -> np_T.NDArray | None:
        """
        ## Description

        Check if the problem has already been integrated, and return the result.
        """

        if self.solved:
            return self.us

    def newstep(self) -> float:
        """
        ## Description

        Compute the next step size based on the current and previous local error. Only useful
        for adaptive solvers.

        :returns float:
            The next step value.
        """
        raise NotImplementedError("Subclasses should implement this function!")

    def step(self, tn: float, un: np_T.NDArray) -> np_T.NDArray:
        """
        ## Description

        Compute the next estimate from the prior step.

        :returns ndarray:
            Computed vector.
        """

        raise NotImplementedError("Subclasses should implement this function!")

    def integrate(self):
        """
        ## Description

        Perform N steps using the solver step method. Should return estimates `us`, but the
        user can also access the solution through class fields.

        If run a second time, should return the previously integrated value without integrating
        again.
        """

        raise NotImplementedError("Subclasses should implement this function!")


class ExplicitEuler(Solver):
    """
    ## Description

    Solver using the Explicit Euler method.
    """

    def __init__(self, ivp: IVP, Nt: int):
        super().__init__(ivp, Nt)

    def step(self, tn: float, un: np_T.NDArray):
        return un + self.dt * self.ivp.f(tn, un)

    def integrate(self):
        solution = self.check_solved()
        if solution is not None:
            return solution

        self.us[0, :] = self.u
        for i in range(self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1, :] = self.u

        self.solved = True
        return self.us


class ImplicitEuler(Solver):
    """
    ## Description

    Only setup to work with the Linear Test Equation (LTE) class. Uses the linear system
    `A` directly to compute the next step.

    We store the LU decomposition to speed up the integration.
    """

    def __init__(self, ivp: IVP, Nt: int):
        super().__init__(ivp, Nt)

        # TODO Whether the matrix `A` is treated as sparse should be dynamically determined
        # or passed by a parameter.
        dt = self.dt
        A = self.ivp.A
        I = np.eye(A.shape[0])
        self.lu_piv = sp_alg.lu_factor(I - dt*A)

    def step(self, tn: float, un: np_T.NDArray):
        # Solve the linear system (I - A*dt)u_{n+1} = u_{n}
        return sp_alg.lu_solve(self.lu_piv, un)

    def integrate(self):
        solution = self.check_solved()
        if solution is not None:
            return solution

        self.us[0, :] = self.u
        for i in range(self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1, :] = self.u

        self.solved = True
        return self.us


class TrapezoidalEuler(Solver):
    """
    ## Description

    Only setup to work with the Linear Test Equation (LTE) class. Uses the linear system
    `A` directly to compute the next step.

    We store the LU decomposition to speed up the integration.
    """

    def __init__(self, ivp: IVP, Nt: int):
        super().__init__(ivp, Nt)

        dt = self.dt
        A = self.ivp.A
        I = np.eye(A.shape[0])
        self.lu_piv = sp_alg.lu_factor(2*I - dt*A)
        self.RHS = 2*I + dt*A

    def step(self, tn: float, un: np_T.NDArray):
        # Solve the linear system (2*I - dt*A)u_{n+1} = (2*I + dt*A)u_{n}
        return sp_alg.lu_solve(self.lu_piv, self.RHS@un)

    def integrate(self):
        solution = self.check_solved()
        if solution is not None:
            return solution

        self.us[0, :] = self.u
        for i in range(self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1, :] = self.u

        self.solved = True
        return self.us


class RK4(Solver):
    """
    ## Description

    Solver using the RK4 method, using 4 points in the vector field to compute a weighted
    average for the next step.
    """

    def __init__(self, ivp: IVP, Nt: int):
        super().__init__(ivp, Nt)

    def step(self, tn: float, un: np_T.NDArray):
        dt = self.dt
        ivp = self.ivp

        Y1 = ivp.f(tn, un)
        Y2 = ivp.f(tn + dt/2, un + dt/2*Y1)
        Y3 = ivp.f(tn + dt/2, un + dt/2*Y2)
        Y4 = ivp.f(tn + dt, un + dt*Y3)

        return un + dt/6 * (Y1 + 2*Y2 + 2*Y3 + Y4)

    def integrate(self):
        solution = self.check_solved()
        if solution is not None:
            return solution

        self.us[0, :] = self.u
        for i in range(self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1, :] = self.u

        self.solved = True
        return self.us


class RK34(Solver):
    """
    ## Description

    Solver using RK3 to evaluate the next step, and RK4 to determine the step size
    adjustment between steps.
    """

    def __init__(self, ivp: IVP, tol: float = 1e-4):
        super().__init__(ivp=ivp, tol=tol, adaptive=True)

        self.k = 4  # Order of convergence
        self.errest = None  # Current local error
        self.errestold = self.tol  # Last step local error

        # Compute starting step size
        self.dt = np.abs(self.ivp.T - self.ivp.t0)*(self.tol**(1/self.k)) / \
            (100*(1+np.linalg.norm(self.ivp.f(self.ivp.t0, self.ivp.y0))))

    def newstep(self):
        tol = self.tol
        k = self.k
        hn = self.dt
        e = self.errest
        e_prev = self.errestold

        fir = pow(tol/e, 2/(3*k))
        sec = pow(tol/e_prev, -1/(3*k))
        return fir * sec * hn

    def step(self, tn: float, un: np_T.NDArray):
        h = self.dt

        ivp = self.ivp
        Y1 = ivp.f(tn, un)
        Y2 = ivp.f(tn + h/2, un + h/2*Y1)
        Y3 = ivp.f(tn + h/2, un + h/2*Y2)
        Z3 = ivp.f(tn + h, un - h*Y1 + 2*h*Y2)
        Y4 = ivp.f(tn + h, un + h*Y3)

        # Store local error compared to RK4 using 2-norm: l_{n+1}
        self.errest = np.linalg.norm(h/6*(2*Y2 + Z3 - 2*Y3 - Y4))

        return un + h/6 * (Y1 + 4*Y2 + Z3)

    def integrate(self):
        solution = self.check_solved()
        if solution is not None:
            return solution

        tn = self.ivp.t0

        # Init grid and us with starting point
        self.grid.append(tn)
        self.us.append(self.u)

        progressing = True
        while progressing:
            # Update step size to be no further than T if needed
            if tn + self.dt > self.ivp.T:
                progressing = False
                self.dt = self.ivp.T - tn

            # Perform step
            self.u = self.step(tn, self.u)

            # Update time
            if progressing:
                tn += self.dt
            else:
                tn = self.ivp.T

            self.grid.append(tn)
            self.us.append(self.u)

            # Update h
            self.dt = self.newstep()

        # Convert the dynamic grid and us to static np arrays
        self.grid = np.array(self.grid)
        self.us = np.vstack(self.us)

        self.solved = True
        return self.us


### EVALUATOR CLASSES ###


class Evaluator():
    """
    ## Description

    Exposes a few functions to aggregate error values either local errors along the 
    solution steps, or global errors at the end of the solution.
    """

    def __init__(self, ivp: IVP, Solver: Solver):
        self.ivp = ivp
        self.Solver = Solver

    def errvstime(self, N: int, err_type: ErrorTypes = "absolute"):
        """
        ## Description

        Return local errors from all steps along a single integration with `N` steps.
        """

        check_literal(err_type, ErrorTypes)

        solver = self.Solver(self.ivp, N)
        grid = solver.grid
        us = solver.integrate()
        ys = np.zeros(us.shape)

        for i, tk in enumerate(grid):
            ys[i, :] = self.ivp.exact(tk)

        errs = np.array([get_error(us[i], ys[i], err_type)
                        for i in range(N + 1)])
        return errs, grid

    def errvsh(self, Ns: list[int], err_type: ErrorTypes = "absolute"):
        """
        ## Description

        Return global errors from integrating for each `N` in `Ns`.
        """

        check_literal(err_type, ErrorTypes)

        errs = []
        hs = []

        # Compute the exact solution at time T
        exact_sol = self.ivp.exact(self.ivp.T)

        for N in Ns:
            solver = self.Solver(self.ivp, N)
            us = solver.integrate()
            errs.append(get_error(us[-1], exact_sol, err_type))
            hs.append(solver.dt)

        return np.array(errs), np.array(hs)
