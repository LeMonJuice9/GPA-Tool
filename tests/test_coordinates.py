import numpy as np

from gpa_phase_tool.coordinates import dq, real_space_axes, reciprocal_axes


def test_real_space_y_points_up():
    x, y = real_space_axes(4, 3, 0.5, 0.25)
    assert np.allclose(x, [0.0, 0.5, 1.0, 1.5])
    assert np.allclose(y, [0.5, 0.25, 0.0])


def test_reciprocal_qy_is_physical_not_row_direction():
    qx, qy = reciprocal_axes(4, 4, 1.0, 1.0)
    assert np.allclose(qx, [-0.5, -0.25, 0.0, 0.25])
    assert np.allclose(qy, [0.5, 0.25, -0.0, -0.25])
    assert dq(4, 5, 0.5, 0.25) == (0.5, 0.8)
