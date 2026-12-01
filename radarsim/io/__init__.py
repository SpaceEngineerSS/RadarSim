"""Scenario files, recordings and reports."""

__all__ = ["ReplayLoader", "SimulationState"]


def __getattr__(name: str):
    # Loaded on first use: reading scenarios should not pull in the recording code.
    if name in __all__:
        from . import replay_loader

        return getattr(replay_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
