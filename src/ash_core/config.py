"""Simulation mode and tick-rate configuration models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DifficultyMode(StrEnum):
    """Stronghold Protocol difficulty protocol."""

    STANDARD = "standard"
    HAZARD = "hazard"
    EXTREME = "extreme"
    ULTIMATE = "ultimate"


class MatchFormat(StrEnum):
    """Single-player vs co-op Alliance match format."""

    SOLO_RAPID = "solo_rapid"
    SOLO_STANDARD = "solo_standard"
    ALLIANCE = "alliance"


class TickRateConfig(BaseModel):
    """Logic frame-rate configuration supporting normal 30 FPS and Boss 20 FPS."""

    model_config = ConfigDict(frozen=True)

    normal_fps: int = Field(default=30, ge=10, le=60)
    boss_fps: int = Field(default=20, ge=10, le=60)
    targeting_scan_interval_frames: int = Field(default=3, ge=1, le=15)
    enable_boss_frame_drop_jitter: bool = False
    jitter_min_fps: int = Field(default=15, ge=5, le=30)


class RewardConfig(BaseModel):
    """Victory-gated cooperative-competitive reward configuration.

    Cooperative gate: the team MUST clear the Final Assault (``victory=True``) before any
    adversarial Boss DPS share or MVP ranking bonus is awarded. On defeat, competitive
    bonuses are strictly zero so agents never grief teammates into a team wipe.
    """

    model_config = ConfigDict(frozen=True)

    round_clear_bonus: float = Field(default=0.15, ge=0.0)
    perfect_round_bonus: float = Field(default=0.05, ge=0.0)
    lp_loss_penalty: float = Field(default=0.03, ge=0.0)
    elimination_penalty: float = Field(default=1.0, ge=0.0)
    victory_base_bonus: float = Field(default=2.0, ge=0.0)
    defeat_boss_progress_weight: float = Field(default=0.5, ge=0.0)
    adversarial_boss_share_weight: float = Field(default=4.0, ge=0.0)
    adversarial_rank_bonuses: tuple[float, float, float, float] = (1.2, 0.3, -0.3, -1.2)


class ModeConfig(BaseModel):
    """Rule parameters for Ultimate & Alliance Stronghold Protocol simulations."""

    model_config = ConfigDict(frozen=True)

    game_version: str = "act3autochess@V3_1"
    mode_id: str | None = None
    difficulty: DifficultyMode = DifficultyMode.ULTIMATE
    match_format: MatchFormat = MatchFormat.ALLIANCE
    num_seats: int = Field(default=4, ge=1, le=4)
    total_rounds: int = Field(default=14, ge=9, le=20)
    regulation_level: int = Field(default=20, ge=0, le=20)
    prep_seconds: float = Field(default=70.0, gt=0.0)
    draft_choices_count: int = Field(default=6, ge=1)
    draft_first_seconds: float = Field(default=30.0, gt=0.0)
    draft_other_seconds: float = Field(default=16.0, gt=0.0)
    ultimate_speed_scale_from_round: int = Field(default=3, ge=1)
    ultimate_enemy_speed_multiplier: float = Field(default=1.30, ge=1.0)
    coop_defense_grants_bond_stacks: bool = False
    merge_team_hp_on_final_boss: bool = True
    teammate_strategies: tuple[str, ...] = ("legacy",)
    tick_rate: TickRateConfig = Field(default_factory=TickRateConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)

    def enemy_speed_multiplier(self, round_index: int) -> float:
        """Return effective enemy movement-speed multiplier for a round."""
        if (
            self.difficulty == DifficultyMode.ULTIMATE
            and round_index >= self.ultimate_speed_scale_from_round
        ):
            return self.ultimate_enemy_speed_multiplier
        return 1.0
