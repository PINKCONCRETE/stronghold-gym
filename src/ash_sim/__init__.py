"""Standalone deterministic simulation engine and RL environment wrappers."""

from gymnasium.envs.registration import register

from ash_sim.ai_env import StrongholdEnv, decode_action, encode_action
from ash_sim.backend import InMemoryMockBackend, NodeIpcBackend, SimBackend
from ash_sim.env import StrongholdSingleSeatEnv
from ash_sim.marl_env import StrongholdAllianceAECEnv
from ash_sim.rich_env import ParallelNodeVecEnv, StrongholdRichEnv, build_rich_obs_space
from ash_sim.targeting import TargetCandidate, UnitTargetingProfile, select_target
from ash_sim.tick_scheduler import TickScheduler

register(id="Stronghold-v0", entry_point="ash_sim.ai_env:StrongholdEnv")

__all__ = [
    "InMemoryMockBackend",
    "NodeIpcBackend",
    "ParallelNodeVecEnv",
    "SimBackend",
    "StrongholdAllianceAECEnv",
    "StrongholdEnv",
    "StrongholdRichEnv",
    "StrongholdSingleSeatEnv",
    "TargetCandidate",
    "TickScheduler",
    "UnitTargetingProfile",
    "build_rich_obs_space",
    "decode_action",
    "encode_action",
    "select_target",
]
