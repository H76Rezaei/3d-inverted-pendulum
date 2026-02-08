"""
Grid-based data generator for 3D inverted pendulum stabilization.
Generates state-control pairs using iLQR with checkpointing support.
"""

import numpy as np
import pickle
import time
import os
import gc
from tqdm import tqdm
from ILQR_Controller_V2 import iLQR3DPendulum


class CombinedDataGenerator:
    """
    Data generator with grid-based sampling and incremental checkpointing.
    State space: [x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot] (8D)
    """

    def __init__(self, system_params=None):
        """
        Initialize data generator with system parameters.

        Args:
            system_params: Dictionary containing M, m, L, g, b_theta, b_phi, b_cart
        """
        if system_params is None:
            system_params = {
                'M': 2.0, 'm': 1.0, 'L': 1.5, 'g': 9.81,
                'b_theta': 0.5, 'b_phi': 0.5, 'b_cart': 0.01
            }

        self.system_params = system_params
        self.ilqr = iLQR3DPendulum(
            T=50, dt=0.02,
            M=system_params['M'], m=system_params['m'],
            L=system_params['L'], g=system_params['g'],
            b_theta=system_params['b_theta'],
            b_phi=system_params['b_phi'],
            b_cart=system_params['b_cart'],
            verbose=False
        )

        print("Data Generator initialized")
        self.ilqr.print_summary()
    
    def generate_grid_samples(self, n_samples=100000):
        """
        Generate stratified grid samples from operating region.

        Operating region for stabilization:
        - Cart: x, y ∈ [-0.3, 0.3]m, velocities ∈ [-0.8, 0.8]m/s
        - Pendulum: θ ∈ [150°, 210°], φ ∈ [-23°, 23°]
        - Angular velocities: ∈ [-1.5, 1.5]rad/s

        Args:
            n_samples: Number of samples to generate

        Returns:
            Array of shape (n_samples, 8) containing states
        """
        print(f"\nGenerating {n_samples} grid samples...")

        # Define grid discretization for each dimension
        x_c_range = np.linspace(-0.3, 0.3, 8)
        y_c_range = np.linspace(-0.3, 0.3, 8)
        x_c_dot_range = np.linspace(-0.8, 0.8, 6)
        y_c_dot_range = np.linspace(-0.8, 0.8, 6)
        theta_range = np.linspace(np.pi - 0.52, np.pi + 0.52, 12)  # ±30°
        theta_dot_range = np.linspace(-1.5, 1.5, 8)
        phi_range = np.linspace(-0.4, 0.4, 8)  # ±23°
        phi_dot_range = np.linspace(-1.5, 1.5, 6)

        samples = []
        np.random.seed(42)

        # Randomly sample from grid cells
        for _ in range(n_samples):
            state = np.array([
                np.random.choice(x_c_range),
                np.random.choice(x_c_dot_range),
                np.random.choice(y_c_range),
                np.random.choice(y_c_dot_range),
                np.random.choice(theta_range),
                np.random.choice(theta_dot_range),
                np.random.choice(phi_range),
                np.random.choice(phi_dot_range)
            ])
            samples.append(state)

        samples = np.array(samples)

        # Verify distribution centering
        theta_mean = np.mean(samples[:, 4])
        theta_error = abs(theta_mean - np.pi)

        print(f"  θ range: [{np.degrees(samples[:, 4].min()):.1f}°, {np.degrees(samples[:, 4].max()):.1f}°]")
        print(f"  θ mean: {np.degrees(theta_mean):.2f}° (target: 180°)")

        if theta_error > 0.02:
            print("  ⚠️ Warning: Theta distribution not centered at π")

        return samples
    
    def generate_equilibrium_samples(self, n_equilibrium_samples=10000):
        """
        Generate dense samples near equilibrium (upright position).

        Args:
            n_equilibrium_samples: Number of near-equilibrium samples

        Returns:
            Array of shape (n_equilibrium_samples, 8) containing states near equilibrium
        """
        print(f"\nGenerating {n_equilibrium_samples} near-equilibrium samples...")

        equilibrium_states = []
        for _ in range(n_equilibrium_samples):
            state = np.array([
                np.random.uniform(-0.1, 0.1),  # x_c: ±10cm
                np.random.uniform(-0.2, 0.2),  # x_c_dot
                np.random.uniform(-0.1, 0.1),  # y_c
                np.random.uniform(-0.2, 0.2),  # y_c_dot
                np.pi + np.random.uniform(-0.087, 0.087),  # theta: π ± 5°
                np.random.uniform(-0.5, 0.5),  # theta_dot
                np.random.uniform(-0.087, 0.087),  # phi: ±5°
                np.random.uniform(-0.5, 0.5)  # phi_dot
            ])
            equilibrium_states.append(state)

        return np.array(equilibrium_states)
    
    def collect_data(self, states, checkpoint_dir='checkpoints',
                    checkpoint_every=500, resume_from=None, phase_name="data_collection"):
        """
        Solve iLQR for each state and collect optimal controls with checkpointing.

        Args:
            states: Array of states to solve iLQR for
            checkpoint_dir: Directory to save checkpoints
            checkpoint_every: Save checkpoint every N samples
            resume_from: Path to checkpoint file to resume from
            phase_name: Name of collection phase for checkpoint naming

        Returns:
            Dictionary containing states, controls, success_mask, and metadata
        """
        n_samples = len(states)
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Initialize or resume from checkpoint
        if resume_from is not None and os.path.exists(resume_from):
            print(f"\nResuming {phase_name} from: {resume_from}")
            with open(resume_from, 'rb') as f:
                checkpoint = pickle.load(f)

            controls = checkpoint['controls']
            success_mask = checkpoint['success_mask']
            solve_times = checkpoint['solve_times']
            start_idx = checkpoint['last_index'] + 1
            n_saturated = checkpoint['n_saturated']
            print(f"Resuming from index {start_idx}/{n_samples}")
        else:
            print(f"\nStarting {phase_name}")
            controls = np.zeros((n_samples, 2))
            success_mask = np.zeros(n_samples, dtype=bool)
            solve_times = []
            start_idx = 0
            n_saturated = 0

        print(f"Solving iLQR for {n_samples - start_idx} states...")
        print(f"Checkpoints saved every {checkpoint_every} samples")

        start_time = time.time()
        last_checkpoint_time = start_time
        
        try:
            for i in tqdm(range(start_idx, n_samples), initial=start_idx, total=n_samples):
                state = states[i]

                solve_start = time.time()
                try:
                    success = self.ilqr.solve(state)
                    solve_time = time.time() - solve_start

                    if solve_time > 5.0:
                        success = False

                    if success:
                        u = self.ilqr.u_traj[0].copy()
                        u = np.clip(u, -100, 100)  # Apply control limits

                        if abs(u[0]) >= 99.9 or abs(u[1]) >= 99.9:
                            n_saturated += 1

                        controls[i] = u
                        success_mask[i] = True
                        solve_times.append(solve_time)

                except Exception as e:
                    success = False
                    print(f"\nError at index {i}: {e}")

                # Periodic checkpointing
                if (i + 1) % checkpoint_every == 0 or i == n_samples - 1:
                    checkpoint_path = os.path.join(
                        checkpoint_dir,
                        f'{phase_name}_checkpoint_{i+1:06d}.pkl'
                    )

                    checkpoint = {
                        'controls': controls,
                        'success_mask': success_mask,
                        'solve_times': solve_times,
                        'last_index': i,
                        'n_saturated': n_saturated,
                        'states': states,
                        'system_params': self.system_params,
                        'timestamp': time.time(),
                        'phase': phase_name
                    }

                    with open(checkpoint_path, 'wb') as f:
                        pickle.dump(checkpoint, f)
                    gc.collect()

                    # Progress report
                    elapsed = time.time() - last_checkpoint_time
                    last_checkpoint_time = time.time()

                    completed = i + 1
                    success_rate = np.sum(success_mask[:completed]) / completed * 100
                    n_success_so_far = np.sum(success_mask[:completed])
                    saturation_rate = (n_saturated / n_success_so_far * 100) if n_success_so_far > 0 else 0
                    avg_time = np.mean(solve_times) if solve_times else 0

                    print(f"\n  Checkpoint: {checkpoint_path}")
                    print(f"    Progress: {completed}/{n_samples} ({completed/n_samples*100:.1f}%)")
                    print(f"    Success: {success_rate:.1f}% | Saturation: {saturation_rate:.1f}%")
                    print(f"    Avg solve time: {avg_time*1000:.1f}ms | Elapsed: {elapsed:.1f}s")
        
        except KeyboardInterrupt:
            print(f"\n\nInterrupted at index {i}. Saving checkpoint...")

            checkpoint_path = os.path.join(
                checkpoint_dir,
                f'{phase_name}_interrupted_{i:06d}.pkl'
            )

            checkpoint = {
                'controls': controls,
                'success_mask': success_mask,
                'solve_times': solve_times,
                'last_index': i,
                'n_saturated': n_saturated,
                'states': states,
                'system_params': self.system_params,
                'timestamp': time.time(),
                'interrupted': True,
                'phase': phase_name
            }

            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint, f)

            print(f"Checkpoint saved: {checkpoint_path}")
            print(f"To resume: python {__file__} --resume --phase {phase_name}")
            return None
        
        # Collection summary
        total_time = time.time() - start_time
        n_success = np.sum(success_mask)
        success_rate = n_success / n_samples * 100
        saturation_rate = n_saturated / n_success * 100 if n_success > 0 else 0
        avg_solve_time = np.mean(solve_times) if solve_times else 0

        print(f"\n{phase_name} complete:")
        print(f"  Attempted: {n_samples} | Success: {n_success} ({success_rate:.1f}%)")
        print(f"  Saturated: {n_saturated} ({saturation_rate:.1f}%)")
        print(f"  Avg solve time: {avg_solve_time*1000:.1f}ms | Total: {total_time/60:.1f}min")

        if saturation_rate > 50:
            print(f"  ⚠️ High saturation rate: {saturation_rate:.1f}%")
        
        dataset = {
            'states': states[success_mask],
            'controls': controls[success_mask],
            'success_mask': success_mask,
            'solve_times': np.array(solve_times),
            'system_params': self.system_params,
            'n_saturated': n_saturated,
            'phase': phase_name
        }
        
        return dataset
    
    def generate_combined_dataset(self, n_grid_samples=100000, n_equilibrium_samples=0,
                                checkpoint_dir='checkpoints', checkpoint_every=500,
                                grid_resume_from=None, equilibrium_resume_from=None):
        """
        Generate combined dataset with grid and optional equilibrium samples.

        Args:
            n_grid_samples: Number of grid samples from operating region
            n_equilibrium_samples: Number of near-equilibrium samples (optional)
            checkpoint_dir: Directory for saving checkpoints
            checkpoint_every: Checkpoint frequency
            grid_resume_from: Checkpoint to resume grid sampling
            equilibrium_resume_from: Checkpoint to resume equilibrium sampling

        Returns:
            Dictionary containing combined dataset and metadata
        """
        print(f"\nData Generation:")
        print(f"  Grid samples: {n_grid_samples:,}")
        if n_equilibrium_samples > 0:
            print(f"  Equilibrium samples: {n_equilibrium_samples:,} (creates imbalance)")
        print(f"  Total: {n_grid_samples + n_equilibrium_samples:,}")
        
        all_states = []
        all_controls = []

        # Phase 1: Grid sampling
        print(f"\nPhase 1: Grid Sampling")
        grid_states = self.generate_grid_samples(n_grid_samples)
        grid_dataset = self.collect_data(
            grid_states,
            checkpoint_dir=checkpoint_dir,
            checkpoint_every=checkpoint_every,
            resume_from=grid_resume_from,
            phase_name="grid_sampling"
        )

        if grid_dataset is None:
            print("Grid sampling incomplete.")
            return None

        all_states.extend(grid_dataset['states'].tolist())
        all_controls.extend(grid_dataset['controls'].tolist())

        # Phase 2: Equilibrium sampling (optional)
        equilibrium_dataset = None
        if n_equilibrium_samples > 0:
            print(f"\nPhase 2: Equilibrium Sampling")
            equilibrium_states = self.generate_equilibrium_samples(n_equilibrium_samples)
            equilibrium_dataset = self.collect_data(
                equilibrium_states,
                checkpoint_dir=checkpoint_dir,
                checkpoint_every=checkpoint_every,
                resume_from=equilibrium_resume_from,
                phase_name="equilibrium_sampling"
            )

            if equilibrium_dataset is None:
                print("Equilibrium sampling incomplete. Using grid samples only.")
            else:
                all_states.extend(equilibrium_dataset['states'].tolist())
                all_controls.extend(equilibrium_dataset['controls'].tolist())
        
        # Final dataset
        final_states = np.array(all_states)
        final_controls = np.array(all_controls)

        print(f"\nFinal Dataset:")
        print(f"  Total samples: {len(final_states):,}")
        print(f"  Grid: {len(grid_dataset['states']):,}")
        if equilibrium_dataset is not None:
            print(f"  Equilibrium: {len(equilibrium_dataset['states']):,}")

        print(f"\n  Theta: [{np.degrees(final_states[:, 4].min()):.1f}°, "
              f"{np.degrees(final_states[:, 4].max()):.1f}°], "
              f"mean={np.degrees(np.mean(final_states[:, 4])):.1f}°")
        print(f"  Controls: Fx ∈ [{final_controls[:, 0].min():.1f}, {final_controls[:, 0].max():.1f}]N, "
              f"Fy ∈ [{final_controls[:, 1].min():.1f}, {final_controls[:, 1].max():.1f}]N")

        output_path = 'training_data_combined.pkl'
        combined_data = {
            'states': final_states,
            'controls': final_controls,
            'system_params': self.system_params,
            'n_grid_samples': len(grid_dataset['states']),
            'n_equilibrium_samples': len(equilibrium_dataset['states']) if equilibrium_dataset is not None else 0,
            'grid_dataset': grid_dataset,
            'equilibrium_dataset': equilibrium_dataset
        }

        with open(output_path, 'wb') as f:
            pickle.dump(combined_data, f)

        print(f"\nDataset saved: {output_path}")
        return combined_data
    
    def list_checkpoints(self, checkpoint_dir='checkpoints'):
        """
        List all available checkpoints with their status.

        Args:
            checkpoint_dir: Directory containing checkpoints

        Returns:
            List of checkpoint filenames
        """
        if not os.path.exists(checkpoint_dir):
            print(f"No checkpoint directory: {checkpoint_dir}")
            return []

        checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pkl')])

        if not checkpoints:
            print(f"No checkpoints in {checkpoint_dir}")
            return []

        print(f"\nCheckpoints in {checkpoint_dir}:")
        for i, cp in enumerate(checkpoints):
            cp_path = os.path.join(checkpoint_dir, cp)
            with open(cp_path, 'rb') as f:
                data = pickle.load(f)

            last_idx = data['last_index']
            n_success = np.sum(data['success_mask'][:last_idx+1])
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S',
                                     time.localtime(data['timestamp']))
            interrupted = data.get('interrupted', False)
            phase = data.get('phase', 'unknown')

            status = "INTERRUPTED" if interrupted else "COMPLETE"
            print(f"{i+1}. {cp} [{status}]")
            print(f"   Phase: {phase} | Index: {last_idx+1} | Success: {n_success} | {timestamp}")

        return checkpoints


if __name__ == "__main__":
    import sys

    generator = CombinedDataGenerator()

    # Parse command line arguments
    grid_resume = None
    eq_resume = None

    if len(sys.argv) > 1 and sys.argv[1] == '--resume':
        checkpoints = generator.list_checkpoints()

        if not checkpoints:
            print("\nNo checkpoints found. Starting fresh.")
        else:
            if len(sys.argv) > 2 and sys.argv[2] == '--phase':
                phase = sys.argv[3] if len(sys.argv) > 3 else 'grid'
                phase_checkpoints = [cp for cp in checkpoints if phase in cp]
                if phase_checkpoints:
                    latest = os.path.join('checkpoints', phase_checkpoints[-1])
                    print(f"\nResuming {phase} from: {latest}")
                    if 'grid' in phase:
                        grid_resume = latest
                    else:
                        eq_resume = latest
            else:
                latest = os.path.join('checkpoints', checkpoints[-1])
                print(f"\nResuming from: {latest}")
                if 'grid' in checkpoints[-1]:
                    grid_resume = latest
                else:
                    eq_resume = latest
    else:
        print("\nGrid-based Data Generation")
        print("Configuration:")
        print("  - Grid sampling: 100,000 samples")
        print("  - Operating region: θ ∈ [150°, 210°], φ ∈ [-23°, 23°]")
        print("  - Cart: ±30cm position, ±0.8m/s velocity")
        print("  - Checkpoints every 500 samples")
        print("\nUsage:")
        print("  python combined_data_generator_Grid.py           # Start")
        print("  python combined_data_generator_Grid.py --resume  # Resume")
        input("\nPress Enter to start (Ctrl+C to cancel)...")

    # Generate dataset
    dataset = generator.generate_combined_dataset(
        n_grid_samples=100000,
        n_equilibrium_samples=0,
        checkpoint_dir='checkpoints',
        checkpoint_every=500,
        grid_resume_from=grid_resume,
        equilibrium_resume_from=eq_resume
    )

    if dataset is not None:
        print("\n" + "="*60)
        print("DATA GENERATION COMPLETE")
        print("="*60)
        print(f"Total samples: {len(dataset['states']):,}")
        print(f"File: training_data_combined.pkl")

        if 'grid_dataset' in dataset:
            n_attempted = len(dataset['grid_dataset']['success_mask'])
            n_success = np.sum(dataset['grid_dataset']['success_mask'])
            success_rate = n_success / n_attempted * 100

            print(f"\nSuccess rate: {success_rate:.1f}%")
            print(f"Attempted: {n_attempted:,} | Successful: {n_success:,}")

            if success_rate < 70:
                print(f"⚠️ Low success rate. Consider adjusting iLQR parameters.")

        print("\nNext steps:")
        print("  1. Train neural network: python train_nn.py")
        print("  2. Test in simulation: python pendulum_3d_simulation.py")
        print("="*60)
    else:
        print("\nData generation incomplete.")
        print("To resume: python combined_data_generator_Grid.py --resume")