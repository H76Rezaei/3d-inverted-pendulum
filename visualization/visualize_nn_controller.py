"""
Test trained neural network controller on 3D inverted pendulum.
Uses sin/cos angle encoding (10D input) for NN inference.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
from src.controllers.ilqr_v2 import iLQR3DPendulum

MODEL_PATH = "final.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(MODEL_PATH, map_location=device)
state_mean = torch.tensor(checkpoint["state_mean"], dtype=torch.float32).to(device)
state_std = torch.tensor(checkpoint["state_std"], dtype=torch.float32).to(device)
control_mean = torch.tensor(checkpoint["control_mean"], dtype=torch.float32).to(device)
control_std = torch.tensor(checkpoint["control_std"], dtype=torch.float32).to(device)

class NNController(torch.nn.Module):
    """
    Neural network controller with sin/cos angle encoding.
    Input: 10D (positions, velocities, sin/cos angles)
    Output: 2D (Fx, Fy control forces)
    """

    def __init__(self, input_dim=10, output_dim=2, hidden_layers=[8, 32, 64, 64, 32, 16], dropout=0.1):
        super(NNController, self).__init__()

        self.hidden_layers = hidden_layers
        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_layers):
            layers.append(torch.nn.Linear(prev_dim, hidden_dim))
            layers.append(torch.nn.LayerNorm(hidden_dim))
            layers.append(torch.nn.ReLU())

            if i >= len(hidden_layers) // 2 and i < len(hidden_layers) - len(hidden_layers) // 4:
                layers.append(torch.nn.Dropout(dropout * 1.5))
            else:
                layers.append(torch.nn.Dropout(dropout))

            prev_dim = hidden_dim

        layers.append(torch.nn.Linear(prev_dim, output_dim))

        self.network = torch.nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights with Xavier uniform."""
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.network(x)


hidden_layers = checkpoint.get("architecture", [8, 32, 64, 64, 32, 16])
dropout = checkpoint.get("dropout", 0.1)
print(f"Model architecture: 10->{'-'.join(map(str, hidden_layers))}->2")
print(f"Dropout: {dropout}")

model = NNController(input_dim=10, output_dim=2, hidden_layers=hidden_layers, dropout=dropout)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

CONTROL_LIMITS = np.array([[-20.0, 20.0], [-20.0, 20.0]])


class Pendulum3DNN:
    """
    3D inverted pendulum simulation using trained neural network controller.
    Integrates dynamics using RK4 with sin/cos encoded state inputs.
    """

    def __init__(self):
        """Initialize simulation with NN controller."""
        self.M = 2.0
        self.m = 1.0
        self.L = 1.5
        self.g = 9.81
        self.b_theta = 0.5
        self.b_phi = 0.5
        self.dt = 0.02
        self.time = 0.0

        self.state = np.array([0.0, 0.1, 0.0, 0.0, np.deg2rad(155), 0.0, 0.15, 0.0])
        self.ilqr = iLQR3DPendulum(T=50, dt=self.dt, M=self.M, m=self.m, L=self.L, g=self.g,
                                   b_theta=self.b_theta, b_phi=self.b_phi, b_cart=0.01)
        self.Fx = 0.0
        self.Fy = 0.0
        self.paused = False

    def _wrap_angle(self, angle):
        """
        Wrap angle to [-π, π].

        Args:
            angle: Input angle in radians

        Returns:
            Wrapped angle in [-π, π]
        """
        return ((angle + np.pi) % (2 * np.pi)) - np.pi

    def prepare_nn_input(self):
        """
        Convert 8D state to 10D NN input with sin/cos encoding.

        Returns:
            10D array: [x_c, x_c_dot, y_c, y_c_dot, sin(θ), cos(θ), θ_dot, sin(φ), cos(φ), φ_dot]
        """
        x_c, x_c_dot, y_c, y_c_dot, theta, theta_dot, phi, phi_dot = self.state

        nn_input = np.array([
            x_c, x_c_dot, y_c, y_c_dot,
            np.sin(theta), np.cos(theta), theta_dot,
            np.sin(phi), np.cos(phi), phi_dot
        ], dtype=np.float32)

        return nn_input

    def update_control(self):
        """Compute control using trained neural network."""
        inp = self.prepare_nn_input()
        inp_t = torch.from_numpy(inp).unsqueeze(0).to(device)

        inp_t = (inp_t - state_mean) / state_std

        with torch.no_grad():
            u_norm = model(inp_t).cpu().numpy()[0]

        u = u_norm * control_std.cpu().numpy() + control_mean.cpu().numpy()
        u = u.flatten()
        u = np.clip(u, CONTROL_LIMITS[:, 0], CONTROL_LIMITS[:, 1])
        self.Fx, self.Fy = u[0], u[1]

    def dynamics(self, state, u):
        """
        Compute system dynamics.

        Args:
            state: 8D state vector
            u: 2D control input [Fx, Fy]

        Returns:
            8D state derivative
        """
        return self.ilqr.dynamics(state, u)

    def step(self):
        """Execute single simulation step with RK4 integration."""
        if self.paused:
            return
        self.update_control()

        k1 = self.dynamics(self.state, [self.Fx, self.Fy])
        k2 = self.dynamics(self.state + 0.5*self.dt*k1, [self.Fx, self.Fy])
        k3 = self.dynamics(self.state + 0.5*self.dt*k2, [self.Fx, self.Fy])
        k4 = self.dynamics(self.state + self.dt*k3, [self.Fx, self.Fy])
        self.state += self.dt * (k1 + 2*k2 + 2*k3 + k4) / 6
        self.state[4] = ((self.state[4] + np.pi) % (2*np.pi)) - np.pi
        self.state[6] = ((self.state[6] + np.pi) % (2*np.pi)) - np.pi
        self.time += self.dt

    def get_positions(self):
        """
        Compute 3D positions of cart and pendulum mass.

        Returns:
            Tuple of (cart_pos, pendulum_pos) as 3D numpy arrays
        """
        x_c, _, y_c, _, theta, _, phi, _ = self.state
        cart_pos = np.array([x_c, y_c, 0])
        pendulum_pos = np.array([
            x_c + self.L * np.sin(theta) * np.cos(phi),
            y_c + self.L * np.sin(theta) * np.sin(phi),
            -self.L * np.cos(theta)
        ])
        return cart_pos, pendulum_pos


class Visualization:
    """
    Real-time visualization of NN-controlled 3D inverted pendulum.
    Shows 3D view with dynamic camera following and state information display.
    """

    def __init__(self):
        """Initialize visualization with 3D plot and status display."""
        self.pendulum = Pendulum3DNN()
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(121, projection='3d')
        self.cart, = self.ax.plot([0], [0], [0], 'bs', markersize=8)
        self.rod, = self.ax.plot([0, 0], [0, 0], [0, -1.5], 'r-', linewidth=3)
        self.mass, = self.ax.plot([0], [0], [-1.5], 'ro', markersize=6)

        self.view_size = 3.0

        self.text_ax = self.fig.add_subplot(122)
        self.text_ax.axis('off')
        self.theta_text = self.text_ax.text(0.1, 0.5, '', transform=self.text_ax.transAxes,
                                        fontsize=14, verticalalignment='center',
                                        family='monospace',
                                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9))

        self.ax.set_title("3D Inverted Pendulum - NN Controller")
        self.anim = animation.FuncAnimation(self.fig, self.animate, interval=30, blit=False, cache_frame_data=False)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        plt.show()

    def animate(self, frame):
        """
        Animation update callback.

        Args:
            frame: Frame number (unused)

        Returns:
            Tuple of updated plot elements
        """
        self.pendulum.step()
        cart_pos, pend_pos = self.pendulum.get_positions()
        self.cart.set_data_3d([cart_pos[0]], [cart_pos[1]], [cart_pos[2]])
        self.mass.set_data_3d([pend_pos[0]], [pend_pos[1]], [pend_pos[2]])
        self.rod.set_data_3d([cart_pos[0], pend_pos[0]],
                             [cart_pos[1], pend_pos[1]],
                             [cart_pos[2], pend_pos[2]])

        # Dynamic camera following
        center_x = cart_pos[0]
        center_y = cart_pos[1]

        z_min = min(cart_pos[2], pend_pos[2]) - 0.5
        z_max = max(cart_pos[2], pend_pos[2]) + 0.5
        z_range = z_max - z_min
        if z_range < 2.0:
            z_center = (z_max + z_min) / 2
            z_min = z_center - 1.0
            z_max = z_center + 1.0

        self.ax.set_xlim([center_x - self.view_size, center_x + self.view_size])
        self.ax.set_ylim([center_y - self.view_size, center_y + self.view_size])
        self.ax.set_zlim([z_min, z_max])

        # Update status display
        theta_deg = np.degrees(self.pendulum.state[4])
        phi_deg = np.degrees(self.pendulum.state[6])
        theta_dot = self.pendulum.state[5]
        phi_dot = self.pendulum.state[7]
        fx, fy = self.pendulum.Fx, self.pendulum.Fy

        self.theta_text.set_text(
            f'Theta: {theta_deg:.1f}°\n'
            f'Phi: {phi_deg:.1f}°\n'
            f'Theta_dot: {theta_dot:.2f} rad/s\n'
            f'Phi_dot: {phi_dot:.2f} rad/s\n'
            f'Control: Fx={fx:.1f}N, Fy={fy:.1f}N\n'
            f'Time: {self.pendulum.time:.1f}s\n'
            f'Encoding: sin/cos (10D input)'
        )

        return self.cart, self.mass, self.rod, self.theta_text

    def on_key_press(self, event):
        """
        Handle keyboard input.

        Args:
            event: Matplotlib key press event
        """
        if event.key == ' ':
            self.pendulum.paused = not self.pendulum.paused
            print("Paused" if self.pendulum.paused else "Resumed")
        elif event.key == 'r':
            self.pendulum = Pendulum3DNN()
            print("Reset simulation")


if __name__ == "__main__":
    Visualization()
