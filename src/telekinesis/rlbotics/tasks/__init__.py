"""Tasks this library registers with a simulator, alongside the simulator's own.

Each module imports its simulator and registers on import, so it is imported by that simulator's
adapter rather than here: importing this package needs no simulator installed.
"""
