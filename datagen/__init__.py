"""Offline navigation data-generation pipeline (oracle -> validation -> archive).

Kept deliberately free of ``isaaclab``/``isaaclab_nav_task`` imports at package level so
the pure components (terrain cache read side, oracle math, dataset writers) import and
unit-test without launching Isaac Sim. Sim-dependent baking lives in ``scripts/``.
"""
