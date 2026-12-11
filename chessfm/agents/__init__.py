
"""Agent implementations."""

from chessfm.agents.base import Agent
from chessfm.agents.direct_agent import DirectPredictionAgent
from chessfm.agents.continuation_agent import ContinuationSamplingAgent
from chessfm.agents.greedy_capture_agent import GreedyCaptureAgent
from chessfm.agents.random_agent import RandomAgent

__all__ = [
    "DirectPredictionAgent",
    "GreedyCaptureAgent",
    "ContinuationSamplingAgent",
    "Agent",
    "RandomAgent",
]
