"""mover: Mojo verifier for proving runtime contracts and emitting sound compiler hints."""

from mover.pipeline import build_verified, verify_file
from mover.prover import VerificationReport, verify_module

__version__ = "0.1.0"

__all__ = [
    "VerificationReport",
    "__version__",
    "build_verified",
    "verify_file",
    "verify_module",
]
