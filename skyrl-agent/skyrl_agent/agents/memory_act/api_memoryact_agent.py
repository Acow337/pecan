"""Compatibility wrapper for the PECAN API agent implementation."""

from skyrl_agent.agents.pecan.api_pecan_agent import APIPecanReActAgent

APIMemoryReActAgent = APIPecanReActAgent

__all__ = ["APIMemoryReActAgent", "APIPecanReActAgent"]
