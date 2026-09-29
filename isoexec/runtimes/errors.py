"""Errors shared by runtime adapters."""


class ProjectionError(RuntimeError):
    """Model declarations cannot be projected into the requested runtime inputs."""
