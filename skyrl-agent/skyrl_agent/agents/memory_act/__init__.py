"""Backward-compatible imports for the renamed PECAN agent package."""

from skyrl_agent.agents.pecan import (
    APIPecanReActAgent,
    PecanAnswerAgent,
    PecanReActAgent,
    PecanReActTrajectory,
)

APIMemoryReActAgent = APIPecanReActAgent
MemoryAnswerAgent = PecanAnswerAgent
MemoryReActAgent = PecanReActAgent
MemoryReActTrajectory = PecanReActTrajectory

__all__ = [
    "APIMemoryReActAgent",
    "MemoryAnswerAgent",
    "MemoryReActAgent",
    "MemoryReActTrajectory",
    "APIPecanReActAgent",
    "PecanAnswerAgent",
    "PecanReActAgent",
    "PecanReActTrajectory",
]
