from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator


class StageStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    WARNING = "WARNING"
    FAILED = "FAILED"
    STALE = "STALE"


class StageName(str, Enum):
    READ = "read"
    FFT = "fft"
    GVECTOR = "gvector"
    MASK = "mask"
    RAW_PHASE = "raw_phase"
    SYSTEM_CORRECTION = "system_correction"
    SELF_CORRECTION = "self_correction"
    DETREND = "detrend"
    DISPLACEMENT_STRAIN = "displacement_strain"
    EXPORT = "export"


class StageState(BaseModel):
    status: StageStatus = StageStatus.PENDING
    started_at: str | None = None
    finished_at: str | None = None
    parameter_hash: str | None = None
    output_path: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    traceback: str | None = None

    def mark_running(self, parameter_hash: str | None = None) -> None:
        self.status = StageStatus.RUNNING
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.finished_at = None
        self.parameter_hash = parameter_hash
        self.error = None
        self.traceback = None

    def mark_done(self, warnings: list[str] | None = None) -> None:
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self.warnings = warnings or []
        self.status = StageStatus.WARNING if self.warnings else StageStatus.COMPLETED


class ImageMetadata(BaseModel):
    source_path: str
    filename: str
    reader_backend: str
    nx: int
    ny: int
    dx_nm: float
    dy_nm: float
    original_unit: str | None = None
    original_metadata: dict[str, Any] = Field(default_factory=dict)
    acquisition_date: str | None = None
    magnification: float | None = None
    voltage: float | None = None
    manual_scale: bool = False

    @field_validator("nx", "ny")
    @classmethod
    def positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("image dimensions must be positive")
        return value

    @field_validator("dx_nm", "dy_nm")
    @classmethod
    def positive_scale(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("pixel size must be positive and expressed in nm")
        return value

    @computed_field
    @property
    def fov_x_nm(self) -> float:
        return self.nx * self.dx_nm

    @computed_field
    @property
    def fov_y_nm(self) -> float:
        return self.ny * self.dy_nm


class ImageData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    image: np.ndarray
    metadata: ImageMetadata

    @field_validator("image")
    @classmethod
    def two_dimensional(cls, value: np.ndarray) -> np.ndarray:
        arr = np.asarray(value)
        if arr.ndim != 2:
            raise ValueError("only 2D images are supported")
        return arr.astype(np.float32, copy=False)


class InputConfig(BaseModel):
    recursive: bool = False
    pattern: str = "*.dm3"
    dx_nm: float | None = None
    dy_nm: float | None = None


class CoordinateConfig(BaseModel):
    length_unit: Literal["nm"] = "nm"
    reciprocal_unit: Literal["1/nm"] = "1/nm"
    x_positive: Literal["right"] = "right"
    y_positive: Literal["up"] = "up"


class GVectorConfig(BaseModel):
    a_inv_nm: float = 5.20793
    b_inv_nm: float = 3.68256
    gamma_deg: float = 90.0
    theta_deg: float = 0.0
    mask_center_mode: Literal["peak", "expected", "manual"] = "peak"
    reference_mode: Literal["expected", "peak", "manual"] = "expected"
    refine_peak: bool = True
    search_radius_inv_nm: float = 0.35
    g1_peak: tuple[float, float] | None = None
    g2_peak: tuple[float, float] | None = None
    g1_manual: tuple[float, float] | None = None
    g2_manual: tuple[float, float] | None = None

    @field_validator("a_inv_nm", "b_inv_nm", "search_radius_inv_nm")
    @classmethod
    def positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("reciprocal values must be positive")
        return value


class MaskConfig(BaseModel):
    spatial_resolution_fwhm_nm: float = 2.0
    truncate_sigma: float = 3.0

    @field_validator("spatial_resolution_fwhm_nm", "truncate_sigma")
    @classmethod
    def positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("mask parameters must be positive")
        return value


class PhaseConfig(BaseModel):
    convention_sign: Literal[-1] = -1
    unwrap: bool = True
    amplitude_threshold_relative: float = 0.15
    apply_valid_mask_to_unwrapped: bool = False


class InterfaceConfig(BaseModel):
    enabled: bool = True
    x_min_nm: float = 20.0
    x_max_nm: float = 40.0
    min_column_valid_fraction: float = 0.1

    @field_validator("x_min_nm", "x_max_nm")
    @classmethod
    def nonnegative_bounds(cls, value: float) -> float:
        if value < 0:
            raise ValueError("interface x bounds must be non-negative")
        return value

    @field_validator("min_column_valid_fraction")
    @classmethod
    def valid_fraction(cls, value: float) -> float:
        if not 0 < value <= 1:
            raise ValueError("min_column_valid_fraction must be in (0, 1]")
        return value

    @model_validator(mode="after")
    def ordered_bounds(self) -> "InterfaceConfig":
        if self.x_min_nm >= self.x_max_nm:
            raise ValueError("interface x_min_nm must be smaller than x_max_nm")
        return self


class SelfCorrectionConfig(BaseModel):
    enabled_by_default: bool = False
    reference_index_mode: Literal["middle"] = "middle"
    phase_source: Literal["system_corrected", "raw"] = "system_corrected"


class SystemCorrectionConfig(BaseModel):
    model: Literal["joint_displacement_polynomial"] = "joint_displacement_polynomial"
    polynomial_order: int = 3
    extrapolation: Literal["forbid", "warn"] = "forbid"


class DetrendConfig(BaseModel):
    enabled_by_default: bool = False
    mode: Literal["none", "constant_only", "joint_affine_displacement", "joint_quadratic_displacement"] = "joint_affine_displacement"
    robust_loss: Literal["huber", "sigma_clip", "none"] = "huber"


class OutputConfig(BaseModel):
    root: str = "./results"
    layout: Literal["nested", "flat"] = "nested"
    save_hdf5: bool = False
    save_npy: bool = True
    save_float_tiff: bool = True
    save_png_preview: bool = True
    png_max_pixels: int = 4_000_000
    streamlit_preview_max_pixels: int = 1_000_000
    strain_vmin: float = -0.015
    strain_vmax: float = 0.015

    @field_validator("strain_vmax")
    @classmethod
    def finite_strain_max(cls, value: float) -> float:
        if not np.isfinite(value):
            raise ValueError("strain_vmax must be finite")
        return value

    @model_validator(mode="after")
    def ordered_strain_range(self) -> "OutputConfig":
        if not np.isfinite(self.strain_vmin) or self.strain_vmin >= self.strain_vmax:
            raise ValueError("strain_vmin must be finite and smaller than strain_vmax")
        return self


class GPAConfig(BaseModel):
    input: InputConfig = Field(default_factory=InputConfig)
    coordinates: CoordinateConfig = Field(default_factory=CoordinateConfig)
    g_vectors: GVectorConfig = Field(default_factory=GVectorConfig)
    mask: MaskConfig = Field(default_factory=MaskConfig)
    phase: PhaseConfig = Field(default_factory=PhaseConfig)
    interface: InterfaceConfig = Field(default_factory=InterfaceConfig)
    system_correction: SystemCorrectionConfig = Field(default_factory=SystemCorrectionConfig)
    self_correction: SelfCorrectionConfig = Field(default_factory=SelfCorrectionConfig)
    per_image_detrend: DetrendConfig = Field(default_factory=DetrendConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GPAConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls.model_validate(data)
