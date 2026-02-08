# 3D Inverted Pendulum Control with Neural Network

Neural network approximation of iLQR controller for 3D inverted pendulum stabilization.

**Master's Thesis** | Hadiseh Rezaei | TU Darmstadt | 2025

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train neural network
python src/training/train_neural_network.py --dataset training_data.pkl --architecture 64 128 256 256 128 64

# Test controller
python tests/closed_loop_test.py --model best_nn_controller.pth --duration 20

# Visualize (interactive)
python visualization/visualize_nn_controller.py      # NN controller
python visualization/visualize_ilqr_controller.py    # iLQR controller
```

**Controls:** `space` = pause/resume, `r` = reset, `s` = stats (iLQR only)

---

## Repository Structure

```
├── src/
│   ├── controllers/
│   │   ├── ilqr_v1.py              # Early iLQR version (reference)
│   │   └── ilqr_v2.py              # Final iLQR (used in thesis)
│   └── training/
│       └── train_neural_network.py # NN training script
├── tests/
│   └── closed_loop_test.py         # Automated testing (5 test cases)
└── visualization/
    ├── visualize_nn_controller.py  # NN visualization
    └── visualize_ilqr_controller.py # iLQR visualization
```

---

## System Overview

**Problem:** Control a 3D inverted pendulum (cart + spherical pendulum) to upright position

**State:** 8D `[x_c, ẋ_c, y_c, ẏ_c, θ, θ̇, φ, φ̇]`  
**Control:** 2D `[Fx, Fy]`  
**Goal:** Stabilize at θ=180°, φ=0°

**iLQR:** Optimization-based controller (baseline)  
**Neural Network:** Feedforward approximation (faster inference)

---

## Key Results

| Metric | iLQR | Neural Network |
|--------|------|----------------|
| **Inference time** | ~436 ms | ~1.3 ms |
| **Speedup** | 1× | **323×** |
| **Success rate** | 95-100% | ~52% |
| **Training data** | - | 40k samples |

**Conclusion:** NN achieves massive speedup but with reduced reliability. Good for non-critical applications where speed matters.

---

## Usage Details

### Training

```bash
python src/training/train_neural_network.py \
    --dataset training_data.pkl \
    --architecture 64 128 256 256 128 64 \
    --epochs 150 \
    --lr 4e-4 \
    --batch_size 128 \
    --seed 256 \
    --output best_nn_controller.pth
```

**Input:** 10D sin/cos encoded state `[x_c, ẋ_c, y_c, ẏ_c, sin(θ), cos(θ), θ̇, sin(φ), cos(φ), φ̇]`  
**Output:** 2D control `[Fx, Fy]`  
**Training:** AdamW optimizer, MSE loss, early stopping (patience=15)

### Testing

```bash
python tests/closed_loop_test.py --model best_nn_controller.pth --duration 20
```

Runs 5 standardized tests:
1. Perfect equilibrium
2. Small θ disturbance (+5°)
3. Small φ disturbance (+5°)
4. Medium θ disturbance (+10°)
5. Combined disturbances

**Output:** Success rate, duration for each test, pass/fail status

### Using iLQR Directly

```python
from src.controllers.ilqr_v2 import iLQR3DPendulum

ilqr = iLQR3DPendulum(T=50, dt=0.02, verbose=True)
x0 = [0, 0, 0, 0, 2.8, 0, 0.1, 0]  # Near upright
success = ilqr.solve(x0)
u = ilqr.get_control(x0, t=0)  # Returns [Fx, Fy]
```

### Using Trained NN

```python
import torch
import numpy as np

checkpoint = torch.load('nn_controller.pth')
model = NNController(hidden_layers=checkpoint['architecture'])
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Convert state to sin/cos encoding
state = [0, 0, 0, 0, 2.8, 0, 0.1, 0]
nn_input = [state[0], state[1], state[2], state[3],
            np.sin(state[4]), np.cos(state[4]), state[5],
            np.sin(state[6]), np.cos(state[6]), state[7]]

# Normalize, predict, denormalize
nn_input_norm = (nn_input - checkpoint['state_mean']) / checkpoint['state_std']
u_norm = model(torch.tensor(nn_input_norm).float())
u = u_norm * checkpoint['control_std'] + checkpoint['control_mean']
```

---

## iLQR Versions

**V2** (recommended): Adaptive cost weights, direction penalty, enhanced stability → Used for all thesis results  
**V1** (reference): Simpler implementation → Kept for comparison

Both files are in `src/controllers/`, use V2 unless comparing approaches.

---

## Key Findings

1. **Massive speedup possible:** 323× faster with NN
2. **Reliability tradeoff:** NN success rate ~52% vs iLQR ~100%
3. **Data quality matters:** 41k good samples > 80k mediocre samples
4. **Training variance:** Random seed can cause 5× performance variation
5. **Extrapolation fails:** NN struggles outside training distribution

**When to use NN:** Real-time applications where occasional failures are acceptable  
**When to use iLQR:** High-reliability requirements, computational resources available

---

## System Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| M | 2.0 kg | Cart mass |
| m | 1.0 kg | Pendulum mass |
| L | 1.5 m | Pendulum length |
| g | 9.81 m/s² | Gravity |
| dt | 0.02 s | Time step (50 Hz) |

---

## Citation

```bibtex
@mastersthesis{rezaei2025pendulum,
  author = {Rezaei, Hadiseh},
  title = {Control of an Inverted 3D Pendulum using a Neural Network 
           Approximating an Optimization-based Controller},
  school = {TU Darmstadt},
  year = {2025}
}
```

---

## License

MIT License - See [LICENSE](LICENSE) file for details.

**Note:** Research code from Master's thesis. Intended for academic/educational use.
