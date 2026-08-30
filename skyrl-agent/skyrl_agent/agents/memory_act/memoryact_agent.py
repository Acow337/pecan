"""Compatibility wrapper for the PECAN agent implementation."""

from skyrl_agent.agents.pecan.pecan_agent import PecanReActAgent

MemoryReActAgent = PecanReActAgent

__all__ = ["MemoryReActAgent", "PecanReActAgent"]
