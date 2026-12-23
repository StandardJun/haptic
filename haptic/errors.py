"""Errors that callers can handle across HAPTIC modules."""


class InfeasibleContactError(ValueError):
    """The current vertex cannot produce a valid contact for this scene and probe."""
