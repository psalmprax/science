import numpy as np
import pytest

from apedp_dyn.ode.weak_form import weak_system


@pytest.mark.parametrize("size", [5, 7, 9, 13, 21])
def test_cubic_transfer(size: int) -> None:
    t = np.linspace(-1, 1, size)
    x = np.vander(t, 4, increasing=True)
    a, b = weak_system(t, x, lambda z: z, window=size, moment_corrected=True)
    np.testing.assert_allclose(b[0, 1:], a[0, :3] * np.arange(1, 4), atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        weak_system(t * 0, x, lambda z: z, window=size)
