"""Exception types raised by the inference interface."""


class InferenceError(Exception):
    """Base class for every error deliberately raised by ``sar_inference``."""


class BundleError(InferenceError, ValueError):
    """A model bundle is malformed, inconsistent or fails integrity verification."""


class InputError(InferenceError, ValueError):
    """An image or tensor does not satisfy the documented input contract."""
