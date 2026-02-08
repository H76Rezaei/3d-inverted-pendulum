"""
Data collection for 3D inverted pendulum using uniform sampling and sin/cos encoding.
Generates training data with checkpointing and safety features.
Target: θ ∈ [150°, 210°], φ ∈ [-30°, 30°]
"""

import numpy as np
import pickle
import time
import os
from tqdm import tqdm
from ILQR_Controller_V2 import iLQR3DPendulum
import shutil
from datetime import datetime
import traceback

print("\nData Collection - Uniform Sampling")
print("Target: 42,000 samples")
print("Theta: 150° - 210° | Phi: ±30°")
print("Encoding: sin/cos (10D input)\n")

response = input("This will run for several hours. Continue? (y/n): ")
if response.lower() != 'y':
    print("Cancelled.")
    exit()


def prepare_nn_input(state):
    """
    Convert 8D state to 10D NN input with sin/cos encoding.

    Args:
        state: [x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot]

    Returns:
        10D array: [x_c, x_c_dot, y_c, y_c_dot, sin(θ), cos(θ), θ_dot, sin(φ), cos(φ), φ_dot]
    """
    x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot = state
    return np.array([
        x_c, x_c_dot, y_c, y_c_dot,
        np.sin(theta), np.cos(theta), theta_dot,
        np.sin(phi), np.cos(phi), phi_dot
    ])


class EnhancedDataCollector:
    """
    Data collector with checkpointing, backup, and safety features.
    Collects iLQR control data with sin/cos encoded states.
    """

    def __init__(self,
                 checkpoint_dir='hybrid_checkpoints',
                 backup_dir='hybrid_collection_backups',
                 log_file='data_collection.log'):
        """
        Initialize data collector.

        Args:
            checkpoint_dir: Directory for saving checkpoints
            backup_dir: Directory for backup checkpoints
            log_file: Path to log file
        """
        self.system_params = {
            'M': 2.0, 'm': 1.0, 'L': 1.5, 'g': 9.81,
            'b_theta': 0.5, 'b_phi': 0.5, 'b_cart': 0.01
        }

        self.ilqr = iLQR3DPendulum(
            T=50, dt=0.02,
            M=self.system_params['M'],
            m=self.system_params['m'],
            L=self.system_params['L'],
            g=self.system_params['g'],
            b_theta=self.system_params['b_theta'],
            b_phi=self.system_params['b_phi'],
            b_cart=self.system_params['b_cart'],
            verbose=False
        )

        self.checkpoint_dir = checkpoint_dir
        self.backup_dir = backup_dir
        self.log_file = log_file

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)

        self.log(f"Data collector initialized at {datetime.now()}")
        print(f"iLQR initialized | Checkpoint: {checkpoint_dir} | Backup: {backup_dir}")
    
    def log(self, message):
        """Write message to log file with timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_file, 'a') as f:
            f.write(f"[{timestamp}] {message}\n")
    
    def save_checkpoint(self, nn_inputs, controls, success_mask, last_index,
                       states, checkpoint_name, backup=True):
        """
        Save checkpoint with optional backup.

        Args:
            nn_inputs: NN inputs array
            controls: Controls array
            success_mask: Boolean mask of successful solves
            last_index: Last processed index
            states: Original states array
            checkpoint_name: Name for checkpoint file
            backup: Whether to create backup copy

        Returns:
            True if successful, False otherwise
        """
        checkpoint_path = os.path.join(self.checkpoint_dir, f'{checkpoint_name}.pkl')

        checkpoint_data = {
            'nn_inputs': nn_inputs,
            'controls': controls,
            'success_mask': success_mask,
            'last_index': last_index,
            'states': states,
            'system_params': self.system_params,
            'timestamp': time.time(),
            'datetime': datetime.now().isoformat(),
            'encoding': 'sin_cos'
        }

        try:
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)

            if backup:
                backup_path = os.path.join(self.backup_dir, f'{checkpoint_name}_backup.pkl')
                shutil.copy2(checkpoint_path, backup_path)

            self.log(f"Checkpoint saved: {checkpoint_name}")
            return True

        except Exception as e:
            self.log(f"ERROR saving checkpoint {checkpoint_name}: {str(e)}")
            print(f"⚠️ Failed to save checkpoint: {str(e)}")
            return False
    
    def load_latest_checkpoint(self):
        """
        Load the most recent valid checkpoint, trying backups if needed.

        Returns:
            Checkpoint data dictionary or None
        """
        checkpoint_files = [f for f in os.listdir(self.checkpoint_dir)
                           if f.startswith('checkpoint_') and f.endswith('.pkl')]

        if not checkpoint_files:
            return None

        checkpoint_files.sort(key=lambda x: os.path.getmtime(
            os.path.join(self.checkpoint_dir, x)), reverse=True)

        for checkpoint_file in checkpoint_files:
            try:
                checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_file)
                with open(checkpoint_path, 'rb') as f:
                    checkpoint_data = pickle.load(f)

                self.log(f"Loaded checkpoint: {checkpoint_file}")
                print(f"Loaded: {checkpoint_file}")
                return checkpoint_data

            except Exception as e:
                self.log(f"Failed to load {checkpoint_file}: {str(e)}")
                print(f"⚠️ Corrupted: {checkpoint_file}, trying next...")
                continue

        # Try backups
        print("⚠️ Trying backups...")
        backup_files = [f for f in os.listdir(self.backup_dir)
                       if f.endswith('_backup.pkl')]

        if backup_files:
            backup_files.sort(key=lambda x: os.path.getmtime(
                os.path.join(self.backup_dir, x)), reverse=True)

            for backup_file in backup_files:
                try:
                    backup_path = os.path.join(self.backup_dir, backup_file)
                    with open(backup_path, 'rb') as f:
                        checkpoint_data = pickle.load(f)

                    self.log(f"Loaded backup: {backup_file}")
                    print(f"Loaded backup: {backup_file}")
                    return checkpoint_data

                except Exception as e:
                    continue

        self.log("ERROR: No valid checkpoints found")
        return None
    
    def generate_samples_large_stratified(self, n_samples=41000):
        """
        Generate uniform samples from operating region.

        Sampling ranges:
        - θ: π ± 30° (150° - 210°)
        - φ: ±30°
        - Cart: ±0.6m position, ±1.0m/s velocity
        - Angular velocities: ±1.5 rad/s

        Args:
            n_samples: Number of samples to generate

        Returns:
            Array of shape (n_samples, 8) containing states
        """
        print(f"\nGenerating {n_samples:,} uniform samples")

        start_time = time.time()

        theta_range = 0.524  # ±30° rad
        phi_range = 0.524    # ±30° rad

        print(f"  θ: {np.degrees(np.pi - theta_range):.1f}° - {np.degrees(np.pi + theta_range):.1f}°")
        print(f"  φ: ±{np.degrees(phi_range):.1f}°\n")

        # Uniform sampling
        theta = np.pi + np.random.uniform(-theta_range, theta_range, n_samples)
        phi = np.random.uniform(-phi_range, phi_range, n_samples)
        theta_dot = np.random.uniform(-1.5, 1.5, n_samples)
        phi_dot = np.random.uniform(-1.5, 1.5, n_samples)
        x_c = np.random.uniform(-0.6, 0.6, n_samples)
        y_c = np.random.uniform(-0.6, 0.6, n_samples)
        x_c_dot = np.random.uniform(-1.0, 1.0, n_samples)
        y_c_dot = np.random.uniform(-1.0, 1.0, n_samples)

        samples = np.column_stack([
            x_c, x_c_dot, y_c, y_c_dot,
            theta, theta_dot, phi, phi_dot
        ])

        generation_time = time.time() - start_time

        # Verification
        theta_mean = np.mean(theta)
        theta_error = abs(theta_mean - np.pi)

        print(f"Sample Generation Complete:")
        print(f"  Total: {len(samples):,} | Time: {generation_time:.1f}s")
        print(f"  θ: [{np.degrees(theta.min()):.1f}°, {np.degrees(theta.max()):.1f}°], mean={np.degrees(theta_mean):.2f}°")
        print(f"  φ: [{np.degrees(phi.min()):.1f}°, {np.degrees(phi.max()):.1f}°], mean={np.degrees(np.mean(phi)):.2f}°")

        if theta_error > 0.01:
            print(f"  ⚠️ Theta slightly off center")

        self.log(f"Generated {len(samples):,} samples in {generation_time:.1f}s")
        return samples
    
    def collect_controls_with_enhanced_safety(self,
                                              states,
                                              checkpoint_every=10000,
                                              time_checkpoint_minutes=30):
        """
        Collect iLQR controls with checkpointing and safety features.

        Args:
            states: Array of states to solve iLQR for
            checkpoint_every: Save checkpoint every N samples
            time_checkpoint_minutes: Time-based checkpoint frequency (minutes)

        Returns:
            Tuple of (nn_inputs, controls) for successful solves
        """
        n_total = len(states)

        print(f"\nCollecting iLQR Controls")
        print(f"  Samples: {n_total:,}")
        print(f"  Checkpoint: every {checkpoint_every:,} samples or {time_checkpoint_minutes}min")
        print(f"  Output: 10D sin/cos + 2D controls\n")

        # Try to load checkpoint
        checkpoint_data = self.load_latest_checkpoint()

        if checkpoint_data:
            response = input("Resume from checkpoint? (y/n): ")

            if response.lower() == 'y':
                nn_inputs = checkpoint_data['nn_inputs']
                controls = checkpoint_data['controls']
                success_mask = checkpoint_data['success_mask']
                start_idx = checkpoint_data['last_index'] + 1

                print(f"Resumed from {start_idx:,}/{n_total:,}")
                self.log(f"Resumed from {start_idx:,}")
            else:
                nn_inputs = np.zeros((n_total, 10))
                controls = np.zeros((n_total, 2))
                success_mask = np.zeros(n_total, dtype=bool)
                start_idx = 0
        else:
            nn_inputs = np.zeros((n_total, 10))
            controls = np.zeros((n_total, 2))
            success_mask = np.zeros(n_total, dtype=bool)
            start_idx = 0

        start_time = time.time()
        last_checkpoint_time = start_time
        last_time_checkpoint = start_time

        print(f"Starting from index {start_idx:,}")
        print("Press Ctrl+C to safely stop\n")
        
        try:
            for i in tqdm(range(start_idx, n_total),
                         desc="Solving iLQR",
                         initial=start_idx,
                         total=n_total):

                state = states[i]

                try:
                    success = self.ilqr.solve(state)

                    if success:
                        u = self.ilqr.get_control(state, t=0)
                        nn_input = prepare_nn_input(state)

                        nn_inputs[i] = nn_input
                        controls[i] = u
                        success_mask[i] = True

                except Exception as e:
                    if i % 1000 == 0:
                        self.log(f"Solve failed at {i}: {str(e)}")
                    pass

                # Sample-based checkpoint
                if (i + 1) % checkpoint_every == 0:
                    checkpoint_name = f'checkpoint_{i+1:06d}'
                    saved = self.save_checkpoint(
                        nn_inputs, controls, success_mask, i, states, checkpoint_name
                    )

                    if saved:
                        elapsed = time.time() - last_checkpoint_time
                        last_checkpoint_time = time.time()

                        n_success = np.sum(success_mask[:i+1])
                        success_rate = n_success / (i+1) * 100

                        print(f"\n  Checkpoint: {checkpoint_name}")
                        print(f"    Progress: {i+1:,}/{n_total:,} ({(i+1)/n_total*100:.1f}%)")
                        print(f"    Success: {success_rate:.1f}% ({n_success:,})")
                        print(f"    Elapsed: {elapsed:.1f}s")

                        if i + 1 > start_idx:
                            rate = (i + 1 - start_idx) / (time.time() - start_time)
                            remaining = n_total - (i + 1)
                            eta = remaining / rate if rate > 0 else 0
                            print(f"    ETA: {eta/3600:.1f}h")

                # Time-based checkpoint
                time_elapsed = (time.time() - last_time_checkpoint) / 60
                if time_elapsed >= time_checkpoint_minutes:
                    checkpoint_name = f'checkpoint_time_{i:06d}'
                    self.save_checkpoint(
                        nn_inputs, controls, success_mask, i, states,
                        checkpoint_name, backup=True
                    )
                    last_time_checkpoint = time.time()
                    print(f"\n  Time checkpoint ({time_checkpoint_minutes}min)")
        
        except KeyboardInterrupt:
            print(f"\n\nInterrupted. Saving checkpoint...")

            checkpoint_name = f'checkpoint_interrupted_{i:06d}'
            self.save_checkpoint(
                nn_inputs, controls, success_mask, i, states,
                checkpoint_name, backup=True
            )

            self.log(f"Interrupted at {i:,}")
            print("Interrupt checkpoint saved. Run again to resume.")
            exit(0)

        except Exception as e:
            print(f"\n\nUnexpected error: {str(e)}")
            print("Traceback:")
            traceback.print_exc()
            print("\nSaving emergency checkpoint...")

            checkpoint_name = f'checkpoint_emergency_{i:06d}'
            self.save_checkpoint(
                nn_inputs, controls, success_mask, i, states,
                checkpoint_name, backup=True
            )

            self.log(f"EMERGENCY: {str(e)} at {i:,}")
            print("Emergency checkpoint saved.")
            exit(1)

        # Collection complete
        total_time = time.time() - start_time
        n_success = np.sum(success_mask)
        success_rate = n_success / n_total * 100

        print(f"\nCollection Complete:")
        print(f"  Total: {n_total:,} | Success: {n_success:,} ({success_rate:.1f}%)")
        print(f"  Failed: {n_total - n_success:,} ({100-success_rate:.1f}%)")
        print(f"  Time: {total_time/3600:.2f}h | Avg: {total_time/n_total*1000:.1f}ms/sample\n")

        self.log(f"Collection complete: {n_success:,}/{n_total:,}")

        return nn_inputs[success_mask], controls[success_mask]


# Main execution
start_time_total = time.time()

collector = EnhancedDataCollector()

# Generate samples
samples = collector.generate_samples_large_stratified(n_samples=42000)

# Collect controls
nn_inputs, controls = collector.collect_controls_with_enhanced_safety(
    samples,
    checkpoint_every=10000,
    time_checkpoint_minutes=30
)

# Save final dataset
final_dataset = {
    'nn_inputs': nn_inputs,
    'controls': controls,
    'system_params': collector.system_params,
    'n_samples_attempted': len(samples),
    'n_samples_successful': len(nn_inputs),
    'success_rate': len(nn_inputs) / len(samples),
    'encoding': 'sin_cos',
    'input_dim': 10,
    'output_dim': 2,
    'theta_range_deg': [150, 210],
    'phi_range_deg': [-30, 30],
    'input_description': '[x_c, x_c_dot, y_c, y_c_dot, sin(theta), cos(theta), theta_dot, sin(phi), cos(phi), phi_dot]',
    'output_description': '[Fx, Fy]',
    'note': 'Uniform sampling with sin/cos encoding',
    'collection_time_hours': (time.time() - start_time_total) / 3600
}

dataset_filename = 'training_uniform_sincos_hybrid.pkl'
with open(dataset_filename, 'wb') as f:
    pickle.dump(final_dataset, f)

collector.log(f"Dataset saved: {dataset_filename}")
print(f"Dataset saved: {dataset_filename}")