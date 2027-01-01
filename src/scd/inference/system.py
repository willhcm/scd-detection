import os
from dataclasses import dataclass, replace
from typing import Any


def _get_cpu_count() -> int:
    """Return the number of CPUs available to this process."""
    # Slurm allocation takes precedence
    slurm_cpus = os.getenv("SLURM_CPUS_PER_TASK")

    if slurm_cpus:
        return int(slurm_cpus)

    # Local process CPU availability
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1

    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))

    return os.cpu_count() or 1


@dataclass(frozen=True)
class SystemConfig:
    cpu_count: int | None = None

    def __post_init__(self) -> None:
        """Fill in the available CPU count when it was not specified."""
        if self.cpu_count is None:
            object.__setattr__(self, "cpu_count", _get_cpu_count())

    @property
    def gdal_threads(self) -> int:
        """Return the GDAL thread count, keeping at least one thread.

        Returns:
            Number of threads available to GDAL.
        """
        return max(self.cpu_count - 1, 1)


def init(**kwargs: Any) -> SystemConfig:
    """Create and store the system configuration.

    Returns:
        The active system configuration.
    """
    global _cfg
    _cfg = SystemConfig(**kwargs)
    return _cfg


def update(**kwargs: Any) -> SystemConfig:
    """Update the active system configuration.

    Returns:
        The updated system configuration.
    """
    global _cfg
    _cfg = replace(get(), **kwargs)
    return _cfg


def get() -> SystemConfig:
    """Return the active system configuration.

    Returns:
        The active system configuration.
    """
    if _cfg is None:
        raise RuntimeError("system.init() has not been called")
    return _cfg