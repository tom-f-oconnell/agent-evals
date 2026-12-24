"""evalkit: shared parts of the agent evaluations.

Each module is imported on its own, for example ``from evalkit import records``.
Nothing is imported here, so one module can be used before the others exist
and numpy is only needed by ``stats`` and ``power``.

See ``docs/design.md`` for the modules and the signatures that are fixed.
"""

__version__ = "0.1.0"
