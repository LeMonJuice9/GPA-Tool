class GPAToolError(Exception):
    """Base error for GPA phase preprocessing."""


class DM3ReadError(GPAToolError):
    """Raised when DM3 data or calibration cannot be read safely."""


class MetadataError(GPAToolError):
    """Raised when required image metadata is missing or invalid."""


class CoordinateError(GPAToolError):
    """Raised for invalid real or reciprocal coordinates."""


class GVectorError(GPAToolError):
    """Raised for invalid reciprocal lattice vectors."""


class PhaseProcessingError(GPAToolError):
    """Raised when phase extraction, unwrap, or correction fails."""


class ExtrapolationError(GPAToolError):
    """Raised when a model would need forbidden extrapolation."""
