"""PECAN-lite: a small, standalone implementation of plan-guided external context navigation.

A planner inspects `context.txt` with bash and submits a structured plan; an executor (an agent,
or a deterministic interpreter) runs the plan with bash and sub-model calls. No SkyRL dependency.
"""

__version__ = "0.1.0"
