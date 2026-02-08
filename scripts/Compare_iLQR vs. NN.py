#!/usr/bin/env python3
"""
Evaluation metrics:
1. Tracking Error: RMSE and mean error
2. Control Effort: Mean control magnitude
3. Computation Time: Inference time comparison
4. Survival Time: Duration until failure (theta > limit)
5. Angle Errors: Mean theta and phi deviations
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import sys
import os

from src.controllers.ilqr_v2 import iLQR3DPendulum


class NNController(nn.Module):
    """
    Feedforward neural network controller with LayerNorm and adaptive dropout.

    Args:
        input_dim: Input dimension (10 for sin/cos encoding)
        output_dim: Output dimension (2 for Fx, Fy)
        hidden_layers: List of hidden layer sizes
        dropout: Dropout probability
    """
    def __init__(self, input_dim=10, output_dim=2, hidden_layers=[8, 32, 64, 64, 32, 16], dropout=0.1):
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
        u = np.atleast_1d(u).flatten()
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
        Single simulation step using RK4 integration.

        Args:
            x: Current state
            u: Control input

        Returns:
            Next state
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


def load_nn_model(model_path, device):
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
    return model, state_mean, state_std, control_mean, control_std


def run_nn_controller(model, state_mean, state_std, control_mean, control_std,
                      x0, target_state, max_time=60.0, dt=0.02,
                      theta_limit_deg=30.0, device='cpu'):
    """
    Run NN controller and collect metrics.

    Args:
        model: Trained neural network
        state_mean: State normalization mean
        state_std: State normalization std
        control_mean: Control normalization mean
        control_std: Control normalization std
        x0: Initial state
        target_state: Target equilibrium state
        max_time: Maximum simulation time
        dt: Time step
        theta_limit_deg: Failure threshold in degrees
        device: Torch device

    Returns:
        Dictionary with survival_time, failed, states, controls, times, inference_times
    """
    sim = PendulumSimulator(dt=dt)
    x = x0.copy()
    t = 0.0
    max_steps = int(max_time / dt)

    states = [x.copy()]
    controls = []
    times = [0.0]
    inference_times = []

    theta_limit_rad = np.deg2rad(theta_limit_deg)
    failed = False

    for _ in range(max_steps):
        theta_error = angle_distance(x[4], target_state[4])

        if theta_error > theta_limit_rad:
            failed = True
            break

        nn_input = prepare_nn_input(x)
        nn_input_norm = (nn_input - state_mean) / state_std

        start_time = time.perf_counter()
        with torch.no_grad():
            nn_input_tensor = torch.from_numpy(nn_input_norm).float().to(device)
            u_norm = model(nn_input_tensor).cpu().numpy()
        inference_time = (time.perf_counter() - start_time) * 1000
        inference_times.append(inference_time)

        u = u_norm * control_std + control_mean
        u = np.clip(u, -100, 100)

        controls.append(u.copy())

        x = sim.step(x, u)
        t += dt

        states.append(x.copy())
        times.append(t)
    
    return {
        'survival_time': t,
        'failed': failed,
        'states': np.array(states),
        'controls': np.array(controls),
        'times': np.array(times),
        'inference_times': np.array(inference_times)
    }


def run_ilqr_controller(x0, target_state, max_time=60.0, dt=0.02,
                        theta_limit_deg=30.0, replan_freq=5):
    """
    Run iLQR controller with MPC-style receding horizon.

    Args:
        x0: Initial state
        target_state: Target equilibrium state
        max_time: Maximum simulation time
        dt: Time step
        theta_limit_deg: Failure threshold in degrees
        replan_freq: Steps between replanning

    Returns:
        Dictionary with survival_time, failed, states, controls, times, inference_times
    """
    sim = PendulumSimulator(dt=dt)
    ilqr = iLQR3DPendulum(T=50, dt=dt, verbose=False)
    
    x = x0.copy()
    t = 0.0
    max_steps = int(max_time / dt)
    
    states = [x.copy()]
    controls = []
    times = [0.0]
    solve_times = []
    
    theta_limit_rad = np.deg2rad(theta_limit_deg)
    failed = False

    prev_solve_success = False
    last_valid_control = np.zeros(2)
    steps_since_replan = 0

    for step in range(max_steps):
        theta_error = angle_distance(x[4], target_state[4])

        if theta_error > theta_limit_rad:
            failed = True
            break

        if step % replan_freq == 0:
            start_time = time.perf_counter()

            if prev_solve_success:
                shift = min(replan_freq, ilqr.T - 1)
                x_init = np.vstack([ilqr.x_traj[shift:], ilqr.x_traj[-1:].repeat(shift, axis=0)])
                u_init = np.vstack([ilqr.u_traj[shift:], ilqr.u_traj[-1:].repeat(shift, axis=0)])
                solve_success = ilqr.solve(x, x_init=x_init, u_init=u_init)
            else:
                solve_success = ilqr.solve(x)

            solve_time = (time.perf_counter() - start_time) * 1000
            solve_times.append(solve_time)

            prev_solve_success = solve_success
            steps_since_replan = 0
        else:
            steps_since_replan += 1

        if prev_solve_success and steps_since_replan < len(ilqr.u_traj):
            u = ilqr.u_traj[steps_since_replan].copy()
            last_valid_control = u.copy()
        else:
            u = last_valid_control

        u = np.clip(u, -100, 100)
        controls.append(u.copy())

        x = sim.step(x, u)
        t += dt

        states.append(x.copy())
        times.append(t)
    
    return {
        'survival_time': t,
        'failed': failed,
        'states': np.array(states),
        'controls': np.array(controls),
        'times': np.array(times),
        'inference_times': np.array(solve_times)
    }


def compute_metrics(result, target_state):
    """
    Compute performance metrics.

    Args:
        result: Controller run result dictionary
        target_state: Target equilibrium state

    Returns:
        Dictionary of computed metrics including RMSE, tracking error,
        control effort, angle errors, and computation time
    """
    states = result['states']
    controls = result['controls']

    PI = np.mean(np.linalg.norm(states, axis=1))

    errors = []
    theta_errors = []
    phi_errors = []

    for state in states:
        error = state - target_state
        error[4] = angle_distance(state[4], target_state[4])
        error[6] = angle_distance(state[6], target_state[6])
        errors.append(np.linalg.norm(error))
        theta_errors.append(np.degrees(abs(error[4])))
        phi_errors.append(np.degrees(abs(error[6])))

    errors = np.array(errors)

    rmse = np.sqrt(np.mean(errors**2))
    mean_error = np.mean(errors)

    control_effort = np.mean(np.linalg.norm(controls, axis=1))

    mean_inference_time = np.mean(result['inference_times'])
    
    return {
        'PI': PI,
        'RMSE': rmse,
        'mean_tracking_error': mean_error,
        'control_effort': control_effort,
        'mean_theta_error_deg': np.mean(theta_errors),
        'mean_phi_error_deg': np.mean(phi_errors),
        'mean_computation_time_ms': mean_inference_time,
        'survival_time': result['survival_time'],
        'failed': result['failed']
    }


def generate_test_cases(num_samples, seed=42):
    """
    Generate test cases matching the training distribution.

    Args:
        num_samples: Number of test cases to generate
        seed: Random seed for reproducibility

    Returns:
        List of test case dictionaries with name, category, and state

    State ranges (from training data):
        theta: [150°, 210°], phi: [-30°, 30°]
        theta_dot, phi_dot: [-1.5, 1.5]
        x_c, y_c: [-0.6, 0.6]
        x_c_dot, y_c_dot: [-1.0, 1.0]
    """
    np.random.seed(seed)

    test_cases = []

    for i in range(num_samples):
        theta = np.random.uniform(np.radians(150), np.radians(210))
        phi = np.random.uniform(np.radians(-30), np.radians(30))

        theta_dot = np.random.uniform(-1.5, 1.5)
        phi_dot = np.random.uniform(-1.5, 1.5)

        x_c = np.random.uniform(-0.6, 0.6)
        y_c = np.random.uniform(-0.6, 0.6)
        x_c_dot = np.random.uniform(-1.0, 1.0)
        y_c_dot = np.random.uniform(-1.0, 1.0)

        state = np.array([x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot])
        test_cases.append({
            'name': f'test_{i:03d}',
            'category': 'training_distribution',
            'state': state
        })
    
    return test_cases


def compare_controllers(nn_results, ilqr_results, test_cases, target_state):
    """
    Aggregate and compare controller performance.

    Args:
        nn_results: List of NN controller results
        ilqr_results: List of iLQR controller results
        test_cases: List of test case definitions
        target_state: Target equilibrium state

    Returns:
        Tuple of (comparison dict, nn_metrics list, ilqr_metrics list)
    """

    nn_metrics = [compute_metrics(r, target_state) for r in nn_results]
    ilqr_metrics = [compute_metrics(r, target_state) for r in ilqr_results]
    
    def aggregate(metrics_list):
        return {
            'mean_PI': np.mean([m['PI'] for m in metrics_list]),
            'std_PI': np.std([m['PI'] for m in metrics_list]),
            'mean_RMSE': np.mean([m['RMSE'] for m in metrics_list]),
            'std_RMSE': np.std([m['RMSE'] for m in metrics_list]),
            'mean_tracking_error': np.mean([m['mean_tracking_error'] for m in metrics_list]),
            'std_tracking_error': np.std([m['mean_tracking_error'] for m in metrics_list]),
            'mean_control_effort': np.mean([m['control_effort'] for m in metrics_list]),
            'std_control_effort': np.std([m['control_effort'] for m in metrics_list]),
            'mean_theta_error_deg': np.mean([m['mean_theta_error_deg'] for m in metrics_list]),
            'std_theta_error_deg': np.std([m['mean_theta_error_deg'] for m in metrics_list]),
            'mean_phi_error_deg': np.mean([m['mean_phi_error_deg'] for m in metrics_list]),
            'std_phi_error_deg': np.std([m['mean_phi_error_deg'] for m in metrics_list]),
            'mean_computation_time_ms': np.mean([m['mean_computation_time_ms'] for m in metrics_list]),
            'std_computation_time_ms': np.std([m['mean_computation_time_ms'] for m in metrics_list]),
            'mean_survival_time': np.mean([m['survival_time'] for m in metrics_list]),
            'std_survival_time': np.std([m['survival_time'] for m in metrics_list]),
            'failure_rate': np.mean([m['failed'] for m in metrics_list]) * 100
        }
    
    nn_agg = aggregate(nn_metrics)
    ilqr_agg = aggregate(ilqr_metrics)
    
    speedup = ilqr_agg['mean_computation_time_ms'] / nn_agg['mean_computation_time_ms']
    
    comparison = {
        'nn': nn_agg,
        'ilqr': ilqr_agg,
        'speedup': speedup
    }
    
    return comparison, nn_metrics, ilqr_metrics


def print_comparison_table(comparison):
    """
    Print comparison results in table format.

    Args:
        comparison: Comparison dictionary with nn, ilqr, and speedup data
    """
    nn = comparison['nn']
    ilqr = comparison['ilqr']

    print(f"\n{'='*80}")
    print(f"COMPARISON RESULTS")
    print(f"{'='*80}\n")

    print(f"{'Metric':<45} {'NN Controller':<20} {'iLQR Controller':<20}")
    print(f"{'-'*80}")

    print(f"{'Performance Index (mean ||x||)':<45} {nn['mean_PI']:>10.4f} ± {nn['std_PI']:<7.4f} {ilqr['mean_PI']:>10.4f} ± {ilqr['std_PI']:<7.4f}")
    print(f"{'RMSE Tracking Error':<45} {nn['mean_RMSE']:>10.4f} ± {nn['std_RMSE']:<7.4f} {ilqr['mean_RMSE']:>10.4f} ± {ilqr['std_RMSE']:<7.4f}")
    print(f"{'Mean Tracking Error':<45} {nn['mean_tracking_error']:>10.4f} ± {nn['std_tracking_error']:<7.4f} {ilqr['mean_tracking_error']:>10.4f} ± {ilqr['std_tracking_error']:<7.4f}")
    print(f"{'Control Effort (mean ||u||)':<45} {nn['mean_control_effort']:>10.4f} ± {nn['std_control_effort']:<7.4f} {ilqr['mean_control_effort']:>10.4f} ± {ilqr['std_control_effort']:<7.4f}")
    print(f"{'Mean Theta Error (deg)':<45} {nn['mean_theta_error_deg']:>10.2f} ± {nn['std_theta_error_deg']:<7.2f} {ilqr['mean_theta_error_deg']:>10.2f} ± {ilqr['std_theta_error_deg']:<7.2f}")
    print(f"{'Mean Phi Error (deg)':<45} {nn['mean_phi_error_deg']:>10.2f} ± {nn['std_phi_error_deg']:<7.2f} {ilqr['mean_phi_error_deg']:>10.2f} ± {ilqr['std_phi_error_deg']:<7.2f}")
    print(f"{'Mean Survival Time (s)':<45} {nn['mean_survival_time']:>10.2f} ± {nn['std_survival_time']:<7.2f} {ilqr['mean_survival_time']:>10.2f} ± {ilqr['std_survival_time']:<7.2f}")
    print(f"{'Failure Rate (%)':<45} {nn['failure_rate']:>18.1f}% {ilqr['failure_rate']:>18.1f}%")
    print(f"{'Computation Time (ms)':<45} {nn['mean_computation_time_ms']:>18.3f} {ilqr['mean_computation_time_ms']:>18.3f}")
    print(f"{'-'*80}")
    print(f"{'Speedup Factor':<45} {comparison['speedup']:>18.1f}×")
    print(f"{'='*80}\n")


def main():
    """Main comparison function."""
    parser = argparse.ArgumentParser(description='Scientific Comparison: NN vs iLQR')
    default_nn = os.path.join(src_dir, 'final.pth')
    parser.add_argument('--nn-model', default=default_nn, help='Path to NN model')
    parser.add_argument('--num-tests', type=int, default=2, help='Number of test cases')
    parser.add_argument('--duration', type=float, default=20.0, help='Max simulation time (s)')
    parser.add_argument('--theta-limit', type=float, default=30.0, help='Failure threshold (deg)')
    parser.add_argument('--replan-freq', type=int, default=5, help='iLQR replanning frequency')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', default=os.path.join(src_dir, 'scientific_comparison'), help='Output prefix')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    target_state = np.array([0, 0, 0, 0, np.pi, 0, 0, 0])

    print(f"\n{'='*80}")
    print(f"CONTROLLER COMPARISON")
    print(f"Based on Li et al. (2024)")
    print(f"{'='*80}")
    print(f"\nMetrics:")
    print(f"  1. Tracking Error: RMSE and mean")
    print(f"  2. Control Effort: Mean ||u(t)||")
    print(f"  3. Computation Time: Mean inference time")
    print(f"  4. Survival Time: Duration until failure")
    print(f"  5. Angle Errors: Mean theta and phi deviations")
    print(f"{'='*80}\n")

    print("Loading NN model...")
    model, state_mean, state_std, control_mean, control_std = load_nn_model(args.nn_model, device)
    print("✓ NN model loaded\n")

    print(f"Generating {args.num_tests} test cases...")
    test_cases = generate_test_cases(args.num_tests, args.seed)
    print(f"✓ Generated {len(test_cases)} test cases\n")

    print("Running NN controller tests...")
    nn_results = []
    for tc in tqdm(test_cases, desc="NN Tests"):
        result = run_nn_controller(
            model, state_mean, state_std, control_mean, control_std,
            tc['state'], target_state, args.duration, dt=0.02,
            theta_limit_deg=args.theta_limit, device=device
        )
        nn_results.append(result)
    print("✓ NN tests complete\n")

    print(f"Running iLQR controller tests...")
    ilqr_results = []
    for tc in tqdm(test_cases, desc="iLQR Tests"):
        result = run_ilqr_controller(
            tc['state'], target_state, args.duration, dt=0.02,
            theta_limit_deg=args.theta_limit, replan_freq=args.replan_freq
        )
        ilqr_results.append(result)
    print("✓ iLQR tests complete\n")

    print("Computing comparison metrics...")
    comparison, nn_metrics, ilqr_metrics = compare_controllers(
        nn_results, ilqr_results, test_cases, target_state
    )
    print("✓ Metrics computed\n")

    print_comparison_table(comparison)

    def convert_to_native(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_to_native(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        return obj

    json_file = f"{args.output}.json"
    with open(json_file, 'w') as f:
        json.dump(convert_to_native({
            'comparison_summary': comparison,
            'nn_results': [{
                'test_name': tc['name'],
                'category': tc['category'],
                'metrics': m
            } for tc, m in zip(test_cases, nn_metrics)],
            'ilqr_results': [{
                'test_name': tc['name'],
                'category': tc['category'],
                'metrics': m
            } for tc, m in zip(test_cases, ilqr_metrics)],
            'config': {
                'num_tests': args.num_tests,
                'duration': args.duration,
                'theta_limit_deg': args.theta_limit,
                'replan_freq': args.replan_freq,
                'seed': args.seed,
                'reference': 'Li et al. (2024) - Provably-stable neural network-based control'
            }
        }), f, indent=2)

    print(f"✓ Saved results: {json_file}")

    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}\n")
    print(f"  Speedup:           {comparison['speedup']:.1f}×")
    print(f"  PI Ratio:          {comparison['nn']['mean_PI'] / comparison['ilqr']['mean_PI']:.2f}× (NN/iLQR)")
    print(f"  RMSE Ratio:        {comparison['nn']['mean_RMSE'] / comparison['ilqr']['mean_RMSE']:.2f}× (NN/iLQR)")
    print(f"  Control Effort:    {comparison['nn']['mean_control_effort'] / comparison['ilqr']['mean_control_effort']:.2f}× (NN/iLQR)")
    print(f"  NN Failure Rate:   {comparison['nn']['failure_rate']:.1f}%")
    print(f"  iLQR Failure Rate: {comparison['ilqr']['failure_rate']:.1f}%")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()