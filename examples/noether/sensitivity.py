"""Check a mirror actuator's local optical response in Noether Twin."""

import jax
import numpy as np

# Set precision before dLux creates any module-level arrays.
jax.config.update("jax_enable_x64", True)

from noether_optics.twin.static_mirror import (
    StaticMirrorSpec,
    directional_derivative,
    pixel_power,
)

spec = StaticMirrorSpec()
flat = np.zeros(spec.actuator_count)
direction = np.zeros_like(flat)
direction[13] = 1  # One actuator to the right of centre on the 5 × 5 grid.
grid = dict(spec=spec, pupil_samples=64)

slope = directional_derivative(flat, direction, gain=1.0, **grid)
step_m = 0.1e-9
plus = pixel_power(flat + step_m * direction, gain=1.0, **grid)
minus = pixel_power(flat - step_m * direction, gain=1.0, **grid)
estimate = (plus - minus) / (2 * step_m)

error = np.linalg.norm(estimate - slope) / np.linalg.norm(slope)
print(f"Relative difference between the two slopes: {error:.3g}")
if not error < 1e-5:
    raise RuntimeError("The derivative check failed.")
