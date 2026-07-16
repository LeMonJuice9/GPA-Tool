from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .export import downsample_for_preview


def _downsample_axes(axis, original_len: int, new_len: int):
    if axis is None or original_len == new_len:
        return axis
    stride = max(1, int(np.ceil(original_len / new_len)))
    return axis[::stride][:new_len]


def heatmap_figure(z: np.ndarray, x=None, y=None, title: str = "", colorscale: str = "Gray", zmin=None, zmax=None, max_pixels: int = 1_000_000) -> go.Figure:
    original = np.asarray(z)
    preview = downsample_for_preview(original, max_pixels=max_pixels)
    x_preview = _downsample_axes(x, original.shape[1], preview.shape[1]) if original.ndim == 2 else x
    y_preview = _downsample_axes(y, original.shape[0], preview.shape[0]) if original.ndim == 2 else y
    fig = go.Figure(data=go.Heatmap(z=preview, x=x_preview, y=y_preview, colorscale=colorscale, zmin=zmin, zmax=zmax, colorbar={"len": 0.75}))
    fig.update_layout(title=title, margin=dict(l=20, r=20, t=45, b=20), height=430)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def fft_figure(log_power: np.ndarray, qx: np.ndarray, qy: np.ndarray, markers: dict[str, np.ndarray] | None = None, title: str = "FFT", max_pixels: int = 1_000_000) -> go.Figure:
    fig = heatmap_figure(log_power, x=qx, y=qy, title=title, colorscale="Gray", max_pixels=max_pixels)
    fig.update_xaxes(title="qx (1/nm)")
    fig.update_yaxes(title="qy (1/nm)")
    if markers:
        for name, g in markers.items():
            fig.add_trace(go.Scatter(x=[g[0]], y=[g[1]], mode="markers+text", text=[name], textposition="top center", marker=dict(size=10)))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", text=["0"], textposition="bottom center", marker=dict(size=8, symbol="cross")))
    return fig
