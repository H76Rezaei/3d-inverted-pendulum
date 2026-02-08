#!/usr/bin/env python3
"""
Closed-loop testing for 3D inverted pendulum neural network controller.

Usage:
    python Closed_loop_test.py --model your_model.pth --duration 20
"""

import numpy as np
import torch
import torch.nn as nn
import argparse
import time


class NNController(nn.Module):
    """
    Feedforward neural network controller with LayerNorm and adaptive dropout.

    Args:
        input_dim: Input dimension (10 for sin/cos encoding)
        output_dim: Output dimension (2 for Fx, Fy)
        hidden_layers: List of hidden layer sizes
        dropout: Dropout probability
    """
    def __init__(self, input_dim=10, output_dim=2, hidden_layers=[64, 128, 256, 256, 128, 64], dropout=0.1):
        super(NNController, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            
            if i >= len(hidden_layers) // 2 and i < len(hidden_layers) - len(hidden_layers) // 4:
                layers.append(nn.Dropout(dropout * 1.5))
            else:
                layers.append(nn.Dropout(dropout))
            
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass through the network."""
        return self.network(x)


class PendulumSimulator:
    """
    3D inverted pendulum simulator with RK4 integration.

    Args:
        M: Cart mass
        m: Pendulum mass
        L: Pendulum length
        g: Gravitational acceleration
        b_theta: Theta damping coefficient
        b_phi: Phi damping coefficient
        b_cart: Cart damping coefficient
        dt: Time step
    """

    def __init__(self, M=2.0, m=1.0, L=1.5, g=9.81,
                 b_theta=0.5, b_phi=0.5, b_cart=0.01, dt=0.02):
        self.M, self.m, self.L, self.g = M, m, L, g
        self.b_theta, self.b_phi, self.b_cart = b_theta, b_phi, b_cart
        self.dt = dt

    def dynamics(self, x, u):
        """
        Compute system dynamics.

        Args:
            x: 8D state vector
            u: 2D control input [Fx, Fy]

        Returns:
            8D state derivative
        """
        x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot = x
        Fx, Fy = float(u[0]), float(u[1])
        
        st, ct = np.sin(theta), np.cos(theta)
        sp, cp = np.sin(phi), np.cos(phi)
        
        if abs(st) < 1e-6:
            st = np.sign(st) * 1e-6 if st != 0 else 1e-6
        
        M_total = self.M + self.m
        mL = self.m * self.L
        mL2 = self.m * self.L**2
        
        M_mat = np.array([
            [M_total, 0, mL*ct*cp, -mL*st*sp],
            [0, M_total, mL*ct*sp, mL*st*cp],
            [mL*ct*cp, mL*ct*sp, mL2, 0],
            [-mL*st*sp, mL*st*cp, 0, mL2*st**2]
        ])
        
        rhs = np.array([
            Fx + mL*(theta_dot**2*st*cp + phi_dot**2*st*cp + 2*theta_dot*phi_dot*ct*sp) - self.b_cart*x_c_dot,
            Fy + mL*(theta_dot**2*st*sp + phi_dot**2*st*sp - 2*theta_dot*phi_dot*ct*cp) - self.b_cart*y_c_dot,
            -self.m*self.g*self.L*st + mL2*st*ct*phi_dot**2 - self.b_theta*theta_dot,
            -2*mL2*st*ct*theta_dot*phi_dot - self.b_phi*phi_dot
        ])
        
        try:
            M_reg = M_mat + np.eye(4) * 1e-12
            accel = np.linalg.solve(M_reg, rhs)
        except np.linalg.LinAlgError:
            accel = np.linalg.lstsq(M_mat, rhs, rcond=1e-6)[0]
        
        accel = np.clip(accel, -50, 50)
        
        return np.array([x_c_dot, accel[0], y_c_dot, accel[1],
                        theta_dot, accel[2], phi_dot, accel[3]])

    def step(self, x, u):
        """
        Single simulation step using RK4 integration without angle wrapping.

        Args:
            x: Current state
            u: Control input

        Returns:
            Next state (angles not wrapped to match training conditions)
        """
        k1 = self.dynamics(x, u)
        k2 = self.dynamics(x + 0.5*self.dt*k1, u)
        k3 = self.dynamics(x + 0.5*self.dt*k2, u)
        k4 = self.dynamics(x + self.dt*k3, u)

        x_next = x + self.dt * (k1 + 2*k2 + 2*k3 + k4) / 6

        return x_next


def angle_distance(angle1, angle2):
    """
    Compute shortest angular distance between two angles.

    Args:
        angle1: First angle in radians
        angle2: Second angle in radians

    Returns:
        Absolute angular distance in radians
    """
    diff = np.arctan2(np.sin(angle1 - angle2), np.cos(angle1 - angle2))
    return abs(diff)


def prepare_nn_input(state):
    """
    Convert 8D state to 10D sin/cos encoded input.

    Args:
        state: 8D state vector

    Returns:
        10D input with sin/cos encoding
    """
    x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot = state
    return np.array([
        x_c, x_c_dot, y_c, y_c_dot,
        np.sin(theta), np.cos(theta), theta_dot,
        np.sin(phi), np.cos(phi), phi_dot
    ], dtype=np.float32)


def load_model(model_path, device):
    """
    Load trained neural network model.

    Args:
        model_path: Path to model checkpoint
        device: Torch device (cuda/cpu)

    Returns:
        Tuple of (model, state_mean, state_std, control_mean, control_std)
    """
    checkpoint = torch.load(model_path, map_location=device)

    hidden_layers = checkpoint.get('architecture', [64, 128, 256, 256, 128, 64])
    dropout = checkpoint.get('dropout', 0.1)

    model = NNController(input_dim=10, output_dim=2,
                        hidden_layers=hidden_layers, dropout=dropout).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    state_mean = checkpoint['state_mean']
    state_std = checkpoint['state_std']
    control_mean = checkpoint['control_mean']
    control_std = checkpoint['control_std']

    print(f"\n{'='*80}")
    print(f"MODEL LOADED")
    print(f"{'='*80}")
    print(f"Architecture: {hidden_layers}")
    print(f"{'='*80}\n")

    return model, state_mean, state_std, control_mean, control_std


def run_test(model, state_mean, state_std, control_mean, control_std,
             x0, max_time=20.0, dt=0.02, device='cpu', verbose=True):
    """
    Run closed-loop simulation test with angle-aware failure detection.

    Args:
        model: Trained neural network controller
        state_mean: State normalization mean
        state_std: State normalization std
        control_mean: Control normalization mean
        control_std: Control normalization std
        x0: Initial state
        max_time: Maximum simulation time
        dt: Time step
        device: Torch device
        verbose: Print progress

    Returns:
        Dictionary with states, controls, times, duration, and success status
    """
    sim = PendulumSimulator(dt=dt)

    x = x0.copy()
    t = 0.0

    states = [x.copy()]
    controls = []
    times = [0.0]

    theta_limit = np.radians(30)
    max_steps = int(max_time / dt)

    if verbose:
        print(f"\nStarting test:")
        print(f"  Initial: θ={np.degrees(x[4]):.2f}°, φ={np.degrees(x[6]):.2f}°")
        print(f"  Target duration: {max_time:.1f}s\n")

    for step in range(max_steps):
        nn_input = prepare_nn_input(x)
        nn_input_norm = (nn_input - state_mean) / state_std

        with torch.no_grad():
            nn_input_tensor = torch.from_numpy(nn_input_norm).unsqueeze(0).to(device)
            u_norm = model(nn_input_tensor).cpu().numpy()[0]

        u = (u_norm * control_std.flatten() + control_mean.flatten()).flatten()
        u = np.clip(u, -50, 50).astype(np.float64)

        controls.append(u.copy())

        if verbose and step % 50 == 0:
            theta_err_deg = np.degrees(angle_distance(x[4], np.pi))
            phi_err_deg = np.degrees(angle_distance(x[6], 0))

            print(f"  t={t:5.1f}s: θ={np.degrees(x[4]):7.2f}° (err={theta_err_deg:5.2f}°), "
                  f"φ={np.degrees(x[6]):7.2f}° (err={phi_err_deg:5.2f}°), "
                  f"x_c={x[0]:7.3f}, y_c={x[2]:7.3f}, "
                  f"Fx={u[0]:6.2f}N, Fy={u[1]:6.2f}N")

        x = sim.step(x, u)
        states.append(x.copy())

        t += dt
        times.append(t)

        theta_error = angle_distance(x[4], np.pi)
        if theta_error > theta_limit:
            if verbose:
                print(f"\n  ✗ FAILED at t={t:.2f}s: θ error = {np.degrees(theta_error):.2f}° > {np.degrees(theta_limit):.2f}°")
            break

    states = np.array(states)
    controls = np.array(controls)
    times = np.array(times)

    success = t >= max_time - dt

    if verbose:
        if success:
            print(f"  ✓ SUCCESS: Stabilized for {max_time:.1f}s")
        print(f"\n  Final state:")
        print(f"    θ = {np.degrees(states[-1, 4]):.2f}° (target: 180°)")
        print(f"    φ = {np.degrees(states[-1, 6]):.2f}° (target: 0°)")
        print(f"    Cart: ({states[-1, 0]:.3f}, {states[-1, 2]:.3f}) m")

    return {
        'states': states,
        'controls': controls,
        'times': times,
        'duration': t,
        'success': success
    }


def main():
    """Main function for closed-loop testing."""
    parser = argparse.ArgumentParser(description='Closed-loop test for neural network controller')
    parser.add_argument('--model', required=True, help='Path to model checkpoint')
    parser.add_argument('--duration', type=float, default=20.0, help='Test duration (seconds)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"\n{'='*80}")
    print(f"CLOSED-LOOP TEST")
    print(f"{'='*80}")
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Duration: {args.duration}s")
    print(f"{'='*80}")

    model, state_mean, state_std, control_mean, control_std = load_model(args.model, device)

    test_cases = [
        {
            'name': 'Perfect Equilibrium',
            'state': np.array([0.0, 0.0, 0.0, 0.0, np.pi, 0.0, 0.0, 0.0])
        },
        {
            'name': 'Small θ (+5°)',
            'state': np.array([0.0, 0.0, 0.0, 0.0, np.radians(185), 0.0, 0.0, 0.0])
        },
        {
            'name': 'Small φ (+5°)',
            'state': np.array([0.0, 0.0, 0.0, 0.0, np.pi, 0.0, np.radians(5), 0.0])
        },
        {
            'name': 'Medium θ (+10°)',
            'state': np.array([0.0, 0.0, 0.0, 0.0, np.radians(190), 0.0, 0.0, 0.0])
        },
        {
            'name': 'Combined small',
            'state': np.array([0.1, 0.0, 0.1, 0.0, np.radians(185), 0.0, np.radians(5), 0.0])
        }
    ]
    
    print(f"\nRunning {len(test_cases)} tests...\n")
    print(f"{'='*80}\n")

    results = []
    for i, test_case in enumerate(test_cases):
        print(f"Test {i+1}/{len(test_cases)}: {test_case['name']}")
        print(f"{'─'*80}")

        result = run_test(
            model, state_mean, state_std, control_mean, control_std,
            test_case['state'], max_time=args.duration, device=device, verbose=True
        )

        result['name'] = test_case['name']
        results.append(result)
        print()

    print(f"{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}\n")

    n_success = sum(r['success'] for r in results)
    print(f"Success rate: {n_success}/{len(results)} ({n_success/len(results)*100:.1f}%)\n")

    print(f"{'Test Name':<25} | {'Duration':>10} | {'Status':>10}")
    print(f"{'─'*25}─┼─{'─'*10}─┼─{'─'*10}")

    for r in results:
        status = "✓ PASS" if r['success'] else "✗ FAIL"
        print(f"{r['name']:<25} | {r['duration']:>8.2f}s | {status:>10}")

    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()