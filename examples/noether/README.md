# How sensitive is an image to one mirror actuator?

Move one actuator on a deformable mirror and light shifts between pixels. [Noether Twin](https://github.com/noetherlabs/noether-twin) uses [dLux to propagate the wavefront](https://github.com/noetherlabs/noether-twin/blob/9cc854ea2b48e815badf72f7099deff851e6f512/src/noether_optics/twin/static_mirror.py#L178-L193) from the pupil to the focal plane. [JAX differentiates that calculation](https://github.com/noetherlabs/noether-twin/blob/9cc854ea2b48e815badf72f7099deff851e6f512/src/noether_optics/twin/static_mirror.py#L219-L239) to predict how quickly the power in each pixel changes as the actuator moves.

[This example](sensitivity.py) checks that prediction at a flat mirror command. It simulates two images with the same fixed defocus, moving one actuator by +0.1 nm and then −0.1 nm. Subtracting the images and dividing by 0.2 nm gives a second estimate of the slope at each pixel.

## Run the check

Start in an empty directory on macOS or Linux with Git and [uv](https://docs.astral.sh/uv/). Keep both checkouts side by side.

```bash
git clone --depth 1 --branch noether/example https://github.com/noetherlabs/dLux.git
git clone https://github.com/noetherlabs/noether-twin.git
git -C noether-twin checkout --detach 9cc854ea2b48e815badf72f7099deff851e6f512
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONPATH="$PWD/dLux/src" \
  uv run --isolated --project noether-twin --extra jax --frozen --python 3.11 python dLux/examples/noether/sensitivity.py
```

The script imports dLux from this checkout and uses Noether Twin’s locked dependencies in a temporary environment. The command enables double precision before JAX starts.

## Read the result

```text
Relative difference between the two slopes: 3.56e-07
```

The script divides the norm of the difference between the two slope maps by the norm of the JAX result. The last digits can vary by platform. A relative difference of 0.00001 or larger fails this numerical check.

Both calculations use the same noiseless optical model. Agreement checks the derivative for one actuator at one command. Telescope calibration would require independent measurements.

## Credits

[dLux v0.15.1](https://github.com/LouisDesdoigts/dLux/tree/v0.15.1) by Louis Desdoigts and contributors is distributed under the [BSD 3-Clause license](../../LICENSE.md). [Noether Twin](https://github.com/noetherlabs/noether-twin/blob/9cc854ea2b48e815badf72f7099deff851e6f512/LICENSE) is distributed separately under Apache 2.0.
