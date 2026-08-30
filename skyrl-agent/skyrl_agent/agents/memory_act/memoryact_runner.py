"""Compatibility wrapper for the PECAN trajectory implementation."""

from skyrl_agent.agents.pecan.pecan_runner import PecanReActTrajectory

MemoryReActTrajectory = PecanReActTrajectory

__all__ = ["MemoryReActTrajectory", "PecanReActTrajectory"]
