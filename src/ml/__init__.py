"""RadioUNet-style learned coverage-map estimator.

Pipeline:
    1. download RadioMapSeer dataset → ``assets/radiomapseer/``
    2. train tiny U-Net on (building map + Tx) → coverage map
    3. inference: ~5 ms on RTX 3090, vs Sionna RT's ~seconds

Designed for the Day-1 lecture's Reframing page: shows that the *same*
input/output problem (image → image) is reachable from physics OR from a
learned model, on the same axes.
"""

from src.ml.radiounet import RadioUNet, infer  # noqa: F401
