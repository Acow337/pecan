"""Compatibility wrapper for the PECAN answer agent implementation."""

from skyrl_agent.agents.pecan.pecan_answer_agent import PecanAnswerAgent

MemoryAnswerAgent = PecanAnswerAgent

__all__ = ["MemoryAnswerAgent", "PecanAnswerAgent"]
