"""
Iterative Linear Quadratic Regulator (iLQR) for 3D Inverted Pendulum Control

This module implements an iLQR controller for stabilizing a 3D inverted pendulum
on a cart that can move in the x-y plane. The controller uses backward-forward
passes with regularization and line search to compute optimal control trajectories.

Author: Thesis Project
"""

import numpy as np
import time


class iLQR3DPendulum:
    """
    Iterative Linear Quadratic Regulator for 3D Inverted Pendulum.

    This controller computes optimal control inputs to stabilize a 3D inverted
    pendulum at the upright position. The system has 8 states (cart position
    and velocity in x,y; pendulum angles theta, phi and their velocities) and
    2 control inputs (forces in x,y directions).

    The cost function uses angle wrapping and adaptive weights to ensure smooth
    convergence to the upright position without overshooting.
    """

    def __init__(self,
                 T=50,
                 dt=0.02,
                 M=2.0,
                 m=1.0,
                 L=1.5,
                 g=9.81,
                 b_theta=0.5,
                 b_phi=0.5,
                 b_cart=0.01,
                 max_iters=100,
                 verbose=False):
        """
        Initialize the iLQR controller.

        Parameters:
            T (int): Planning horizon length (number of time steps)
            dt (float): Time step size in seconds
            M (float): Cart mass in kg
            m (float): Pendulum mass in kg
            L (float): Pendulum length in meters
            g (float): Gravitational acceleration in m/s^2
            b_theta (float): Damping coefficient for theta angle
            b_phi (float): Damping coefficient for phi angle
            b_cart (float): Damping coefficient for cart motion
            max_iters (int): Maximum number of iLQR iterations
            verbose (bool): Print iteration details if True
        """
        self.M, self.m, self.L, self.g = M, m, L, g
        self.b_theta, self.b_phi = b_theta, b_phi
        self.b_cart = b_cart
        self.dt = dt
        self.T = T
        self.max_iters = max_iters
        self.verbose = verbose

        self.nx = 8  # State dimension: [x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot]
        self.nu = 2  # Control dimension: [Fx, Fy]

        # Cost matrices: Q for running cost, R for control cost, Qf for terminal cost
        self.Q_strict = np.diag([10.0, 1.0, 10.0, 1.0, 200.0, 20.0, 100.0, 10.0])
        self.R_strict = np.diag([0.1, 0.1])
        self.Qf_strict = self.Q_strict * 8

        self.Q = self.Q_strict.copy()
        self.R = self.R_strict.copy()
        self.Qf = self.Qf_strict.copy()

        self.reset_trajectory()

        # Regularization parameters for numerical stability
        self.reg_min = 1e-6
        self.reg_max = 1e6
        self.reg_factor = 2.0

        # Line search parameters
        self.line_search_alphas = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])
        self.min_cost_improvement = 1e-4

    def reset_trajectory(self):
        """Initialize or reset the nominal trajectory and control gains."""
        self.x_traj = np.zeros((self.T + 1, self.nx))
        self.u_traj = np.zeros((self.T, self.nu))

        # Feedback gains from backward pass
        self.K = np.zeros((self.T, self.nu, self.nx))
        self.k = np.zeros((self.T, self.nu))

        # Value function and derivatives
        self.V = np.zeros(self.T + 1)
        self.Vx = np.zeros((self.T + 1, self.nx))
        self.Vxx = np.zeros((self.T + 1, self.nx, self.nx))

    def dynamics(self, x, u):
        """
        Compute continuous-time dynamics of the 3D inverted pendulum.

        The system dynamics are derived from the Euler-Lagrange equations for
        a 3D inverted pendulum on a cart with damping.

        Parameters:
            x (ndarray): State vector [x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot]
            u (ndarray): Control input [Fx, Fy]

        Returns:
            ndarray: State derivative dx/dt
        """
        x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot = x
        Fx, Fy = u

        st, ct = np.sin(theta), np.cos(theta)
        sp, cp = np.sin(phi), np.cos(phi)

        # Numerical stability for small angles
        if abs(st) < 1e-6:
            st = np.sign(st) * 1e-6 if st != 0 else 1e-6

        M_total = self.M + self.m
        mL = self.m * self.L
        mL2 = self.m * self.L**2

        # Mass matrix for the system
        M_mat = np.array([
            [M_total, 0, mL*ct*cp, -mL*st*sp],
            [0, M_total, mL*ct*sp, mL*st*cp],
            [mL*ct*cp, mL*ct*sp, mL2, 0],
            [-mL*st*sp, mL*st*cp, 0, mL2*st**2]
        ])

        # Right-hand side including forces, coriolis terms, and damping
        rhs = np.array([
            Fx + mL*(theta_dot**2*st*cp + phi_dot**2*st*cp + 2*theta_dot*phi_dot*ct*sp) - self.b_cart*x_c_dot,
            Fy + mL*(theta_dot**2*st*sp + phi_dot**2*st*sp - 2*theta_dot*phi_dot*ct*cp) - self.b_cart*y_c_dot,
            -self.m*self.g*self.L*st + mL2*st*ct*phi_dot**2 - self.b_theta*theta_dot,
            -2*mL2*st*ct*theta_dot*phi_dot - self.b_phi*phi_dot
        ])

        # Solve for accelerations with regularization for numerical stability
        try:
            M_reg = M_mat + np.eye(4) * 1e-12
            accel = np.linalg.solve(M_reg, rhs)
        except np.linalg.LinAlgError:
            accel = np.linalg.lstsq(M_mat, rhs, rcond=1e-6)[0]

        accel = np.clip(accel, -50, 50)

        return np.array([x_c_dot, accel[0], y_c_dot, accel[1],
                        theta_dot, accel[2], phi_dot, accel[3]])

    def discrete_dynamics(self, x, u):
        """
        Compute discrete-time dynamics using 4th-order Runge-Kutta integration.

        Parameters:
            x (ndarray): Current state
            u (ndarray): Control input

        Returns:
            ndarray: Next state x_{t+1}
        """
        k1 = self.dynamics(x, u)
        k2 = self.dynamics(x + 0.5*self.dt*k1, u)
        k3 = self.dynamics(x + 0.5*self.dt*k2, u)
        k4 = self.dynamics(x + self.dt*k3, u)

        x_next = x + self.dt * (k1 + 2*k2 + 2*k3 + k4) / 6

        return x_next

    def linearize_dynamics(self, x, u, eps=1e-6):
        """
        Compute linearization of discrete dynamics using finite differences.

        Parameters:
            x (ndarray): State around which to linearize
            u (ndarray): Control input around which to linearize
            eps (float): Finite difference step size

        Returns:
            tuple: (A, B) matrices where x_{t+1} ≈ A*x_t + B*u_t
        """
        A = np.zeros((self.nx, self.nx))
        B = np.zeros((self.nx, self.nu))

        x_nom = self.discrete_dynamics(x, u)

        # Compute A matrix (gradient w.r.t. state)
        for i in range(self.nx):
            x_pert = x.copy()
            x_pert[i] += eps
            x_pert_next = self.discrete_dynamics(x_pert, u)
            A[:, i] = (x_pert_next - x_nom) / eps

        # Compute B matrix (gradient w.r.t. control)
        for i in range(self.nu):
            u_pert = u.copy()
            u_pert[i] += eps
            x_pert_next = self.discrete_dynamics(x, u_pert)
            B[:, i] = (x_pert_next - x_nom) / eps

        return A, B

    def stage_cost(self, x, u, t):
        """
        Compute stage cost with angle wrapping and adaptive weighting.

        The cost function penalizes deviations from the upright equilibrium
        (theta = pi, phi = 0) with special handling:
        - Angle errors are wrapped to [-pi, pi] for shortest path
        - Direction penalty prevents taking the long way around
        - Adaptive weights increase near the target to reduce oscillations

        Parameters:
            x (ndarray): Current state
            u (ndarray): Control input
            t (int): Time step (used to apply terminal cost)

        Returns:
            float: Stage cost value
        """
        x_target = np.array([0, 0, 0, 0, np.pi, 0, 0, 0])

        # Compute state error with angle wrapping for theta and phi
        x_err = x - x_target
        x_err[4] = self._wrap_angle(x_err[4])
        x_err[6] = self._wrap_angle(x_err[6])

        # Direction penalty: discourage taking the long path to upright position
        theta_current = x[4]
        theta_error = x_err[4]

        if theta_current > 0 and theta_current < np.pi:
            if theta_error < -np.pi/2:
                direction_penalty = 1000.0 * (abs(theta_error) - np.pi/2)**2
            else:
                direction_penalty = 0.0
        else:
            direction_penalty = 0.0

        # Adaptive cost weights: increase penalties near upright to prevent overshoot
        Q_adaptive = self.Q.copy()
        theta_error_mag = abs(x_err[4])

        if theta_error_mag < np.pi/6:
            theta_weight_factor = 1 + 10 * np.exp(-theta_error_mag * 3)
            Q_adaptive[4, 4] *= theta_weight_factor
            Q_adaptive[5, 5] *= theta_weight_factor

            if theta_error_mag < np.pi/18:
                velocity_penalty_factor = 1 + 15 * np.exp(-theta_error_mag * 3)
                Q_adaptive[5, 5] *= velocity_penalty_factor
                Q_adaptive[7, 7] *= velocity_penalty_factor

        # Apply terminal cost at final time step
        if t == self.T:
            Qf_adaptive = self.Qf.copy()
            if theta_error_mag < np.pi/6:
                theta_weight_factor = 1 + 20 * np.exp(-theta_error_mag * 3)
                Qf_adaptive[4, 4] *= theta_weight_factor
                Qf_adaptive[5, 5] *= theta_weight_factor

                if theta_error_mag < np.pi/18:
                    velocity_penalty_factor = 1 + 40 * np.exp(-theta_error_mag * 3)
                    Qf_adaptive[5, 5] *= velocity_penalty_factor
                    Qf_adaptive[7, 7] *= velocity_penalty_factor
            return 0.5 * x_err.T @ Qf_adaptive @ x_err + direction_penalty
        else:
            return 0.5 * x_err.T @ Q_adaptive @ x_err + 0.5 * u.T @ self.R @ u + direction_penalty

    def cost_derivatives(self, x, u, t):
        """
        Compute first and second derivatives of the stage cost.

        Parameters:
            x (ndarray): Current state
            u (ndarray): Control input
            t (int): Time step

        Returns:
            tuple: (lx, lu, lxx, luu, lux) cost derivatives
        """
        x_target = np.array([0, 0, 0, 0, np.pi, 0, 0, 0])
        x_err = x - x_target
        x_err[4] = self._wrap_angle(x_err[4])
        x_err[6] = self._wrap_angle(x_err[6])

        # Compute direction penalty derivative
        theta_current = x[4]
        theta_error = x_err[4]

        if theta_current > 0 and theta_current < np.pi:
            if theta_error < -np.pi/2:
                direction_penalty_derivative = 2000.0 * (abs(theta_error) - np.pi/2) * np.sign(theta_error)
            else:
                direction_penalty_derivative = 0.0
        else:
            direction_penalty_derivative = 0.0

        # Adaptive cost weights
        Q_adaptive = self.Q.copy()
        theta_error_mag = abs(x_err[4])

        if theta_error_mag < np.pi/6:
            theta_weight_factor = 1 + 10 * np.exp(-theta_error_mag * 3)
            Q_adaptive[4, 4] *= theta_weight_factor
            Q_adaptive[5, 5] *= theta_weight_factor

            if theta_error_mag < np.pi/18:
                velocity_penalty_factor = 1 + 15 * np.exp(-theta_error_mag * 3)
                Q_adaptive[5, 5] *= velocity_penalty_factor
                Q_adaptive[7, 7] *= velocity_penalty_factor

        if t == self.T:
            Qf_adaptive = self.Qf.copy()
            if theta_error_mag < np.pi/6:
                theta_weight_factor = 1 + 20 * np.exp(-theta_error_mag * 3)
                Qf_adaptive[4, 4] *= theta_weight_factor
                Qf_adaptive[5, 5] *= theta_weight_factor

                if theta_error_mag < np.pi/18:
                    velocity_penalty_factor = 1 + 40 * np.exp(-theta_error_mag * 3)
                    Qf_adaptive[5, 5] *= velocity_penalty_factor
                    Qf_adaptive[7, 7] *= velocity_penalty_factor
            lx = Qf_adaptive @ x_err
            lx[4] += direction_penalty_derivative
            lu = np.zeros(self.nu)
            lxx = Qf_adaptive
            luu = np.zeros((self.nu, self.nu))
            lux = np.zeros((self.nu, self.nx))
        else:
            lx = Q_adaptive @ x_err
            lx[4] += direction_penalty_derivative
            lu = self.R @ u
            lxx = Q_adaptive
            luu = self.R
            lux = np.zeros((self.nu, self.nx))

        return lx, lu, lxx, luu, lux

    def backward_pass(self, reg=0):
        """
        Perform backward pass to compute optimal feedback gains.

        Uses dynamic programming to compute value function and control gains
        by working backward from terminal time to initial time.

        Parameters:
            reg (float): Regularization parameter added to Quu for numerical stability

        Returns:
            bool: True if backward pass succeeded, False if numerical issues occurred
        """
        x_T = self.x_traj[self.T]
        lx, lu, lxx, luu, lux = self.cost_derivatives(x_T, np.zeros(self.nu), self.T)

        self.V[self.T] = self.stage_cost(x_T, np.zeros(self.nu), self.T)
        self.Vx[self.T] = lx
        self.Vxx[self.T] = lxx

        for t in range(self.T - 1, -1, -1):
            x_t = self.x_traj[t]
            u_t = self.u_traj[t]

            A, B = self.linearize_dynamics(x_t, u_t)
            lx, lu, lxx, luu, lux = self.cost_derivatives(x_t, u_t, t)

            # Q-function derivatives (action-value function)
            Qx = lx + A.T @ self.Vx[t+1]
            Qu = lu + B.T @ self.Vx[t+1]
            Qxx = lxx + A.T @ self.Vxx[t+1] @ A
            Quu = luu + B.T @ self.Vxx[t+1] @ B
            Qux = lux + B.T @ self.Vxx[t+1] @ A

            Quu_reg = Quu + reg * np.eye(self.nu)

            # Compute feedback gains k and K
            try:
                L = np.linalg.cholesky(Quu_reg)
                self.k[t] = -np.linalg.solve(Quu_reg, Qu)
                self.K[t] = -np.linalg.solve(Quu_reg, Qux)
            except np.linalg.LinAlgError:
                if self.verbose:
                    print(f"  Backward pass failed at t={t}, Quu not positive definite")
                return False

            # Update value function
            self.V[t] = (self.stage_cost(x_t, u_t, t) +
                        self.k[t].T @ Qu +
                        0.5 * self.k[t].T @ Quu @ self.k[t])

            self.Vx[t] = (Qx + self.K[t].T @ Quu @ self.k[t] +
                         self.K[t].T @ Qu + Qux.T @ self.k[t])

            self.Vxx[t] = (Qxx + self.K[t].T @ Quu @ self.K[t] +
                          self.K[t].T @ Qux + Qux.T @ self.K[t])

            self.Vxx[t] = 0.5 * (self.Vxx[t] + self.Vxx[t].T)

        return True

    def forward_pass(self, x0, alpha=1.0):
        """
        Perform forward pass to simulate trajectory with updated controls.

        Parameters:
            x0 (ndarray): Initial state
            alpha (float): Line search step size

        Returns:
            tuple: (x_new, u_new, cost_new) updated trajectory and its cost
        """
        x_new = np.zeros((self.T + 1, self.nx))
        u_new = np.zeros((self.T, self.nu))

        x_new[0] = x0
        cost_new = 0

        for t in range(self.T):
            dx = x_new[t] - self.x_traj[t]
            u_new[t] = self.u_traj[t] + alpha * self.k[t] + self.K[t] @ dx
            u_new[t] = np.clip(u_new[t], -100, 100)

            cost_new += self.stage_cost(x_new[t], u_new[t], t)
            x_new[t+1] = self.discrete_dynamics(x_new[t], u_new[t])

        cost_new += self.stage_cost(x_new[self.T], np.zeros(self.nu), self.T)

        return x_new, u_new, cost_new

    def line_search(self, x0, cost_old):
        """
        Perform line search to find step size that decreases cost.

        Parameters:
            x0 (ndarray): Initial state
            cost_old (float): Cost of current trajectory

        Returns:
            tuple: (x_new, u_new, cost_new, alpha) best trajectory found and step size used
        """
        for alpha in self.line_search_alphas:
            x_new, u_new, cost_new = self.forward_pass(x0, alpha)

            if cost_new < cost_old:
                return x_new, u_new, cost_new, alpha

        return self.forward_pass(x0, self.line_search_alphas[-1]) + (self.line_search_alphas[-1],)

    def solve(self, x0, x_init=None, u_init=None):
        """
        Solve the optimal control problem using iLQR.

        Parameters:
            x0 (ndarray): Initial state
            x_init (ndarray, optional): Initial state trajectory guess
            u_init (ndarray, optional): Initial control trajectory guess

        Returns:
            bool: True if converged successfully, False otherwise
        """
        if self.verbose:
            print(f"iLQR solve started")

        # Initialize trajectory
        if x_init is not None:
            self.x_traj = x_init.copy()
        else:
            x_target = np.array([0, 0, 0, 0, np.pi, 0, 0, 0])
            for t in range(self.T + 1):
                alpha = t / self.T
                self.x_traj[t] = (1 - alpha) * x0 + alpha * x_target

        if u_init is not None:
            self.u_traj = u_init.copy()
        else:
            self.u_traj = np.zeros((self.T, self.nu))

        self._forward_simulate_trajectory(x0)
        cost_old = self._calculate_trajectory_cost()

        if self.verbose:
            print(f"Initial cost: {cost_old:.6f}")

        reg = self.reg_min

        # Main iLQR iteration loop
        for iteration in range(self.max_iters):
            start_time = time.time()

            # Backward pass with adaptive regularization
            backward_success = False
            reg_iterations = 0

            while not backward_success and reg < self.reg_max:
                backward_success = self.backward_pass(reg)
                if not backward_success:
                    reg *= self.reg_factor
                    reg_iterations += 1
                    if reg_iterations > 10:
                        break

            if not backward_success:
                if self.verbose:
                    print(f"  Backward pass failed, regularization too high: {reg}")
                break

            # Forward pass with line search
            x_new, u_new, cost_new, alpha = self.line_search(x0, cost_old)
            cost_improvement = cost_old - cost_new

            if cost_improvement > 0:
                self.x_traj = x_new
                self.u_traj = u_new
                cost_old = cost_new

                reg = max(reg / self.reg_factor, self.reg_min)

                solve_time = (time.time() - start_time) * 1000

                if self.verbose:
                    print(f"  Iter {iteration+1:2d}: Cost = {cost_new:.6f}, "
                          f"dCost = {cost_improvement:.2e}, alpha = {alpha:.3f}, "
                          f"reg = {reg:.2e}, time = {solve_time:.1f}ms")

                if cost_improvement < self.min_cost_improvement:
                    if self.verbose:
                        print(f"  Converged after {iteration + 1} iterations")
                    return True
            else:
                if self.verbose:
                    print(f"  Iter {iteration+1:2d}: No improvement found")
                break

        return iteration < self.max_iters - 1

    def _forward_simulate_trajectory(self, x0):
        """
        Forward simulate the trajectory using current controls for consistency.

        Parameters:
            x0 (ndarray): Initial state
        """
        self.x_traj[0] = x0
        for t in range(self.T):
            self.x_traj[t+1] = self.discrete_dynamics(self.x_traj[t], self.u_traj[t])

    def _calculate_trajectory_cost(self):
        """
        Calculate total cost of the current trajectory.

        Returns:
            float: Total trajectory cost
        """
        cost = 0
        for t in range(self.T):
            cost += self.stage_cost(self.x_traj[t], self.u_traj[t], t)
        cost += self.stage_cost(self.x_traj[self.T], np.zeros(self.nu), self.T)
        return cost

    def _wrap_angle(self, angle):
        """
        Wrap angle to [-π, π] range for shortest path calculation.

        Parameters:
            angle (float): Input angle in radians

        Returns:
            float: Wrapped angle in [-π, π]
        """
        return ((angle + np.pi) % (2 * np.pi)) - np.pi

    def get_control(self, x, t=0):
        """
        Get control input for a given state using computed feedback policy.

        Parameters:
            x (ndarray): Current state
            t (int): Time step index

        Returns:
            ndarray: Control input u = u_t + K_t * (x - x_t)
        """
        if t >= self.T:
            return np.zeros(self.nu)

        dx = x - self.x_traj[t]
        u = self.u_traj[t] + self.K[t] @ dx

        return np.clip(u, -100, 100)

    def print_summary(self):
        """Print a summary of the controller configuration."""
        print(f"\niLQR Controller Summary:")
        print(f"  Horizon: {self.T} steps")
        print(f"  Time step: {self.dt} s")
        print(f"  Max iterations: {self.max_iters}")
        print(f"  Regularization: [{self.reg_min:.1e}, {self.reg_max:.1e}]")
        print(f"  Line search alphas: {self.line_search_alphas}")


if __name__ == "__main__":
    ilqr = iLQR3DPendulum(T=30, dt=0.02, verbose=True)
    ilqr.print_summary()

    # Test from near upright position (approximately 160 degrees)
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 2.8, 0.0, 0.1, 0.0])

    start_time = time.time()
    success = ilqr.solve(x0)
    solve_time = time.time() - start_time

    print(f"\nSolver {'converged' if success else 'failed'} in {solve_time:.3f}s")
    print(f"Final cost: {ilqr._calculate_trajectory_cost():.6f}")
