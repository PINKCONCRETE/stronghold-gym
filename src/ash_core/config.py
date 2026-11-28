"""Simulation mode, curriculum, teammate-visibility ablation, and reward configuration models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DifficultyMode(StrEnum):
    """Stronghold Protocol difficulty protocol."""

    FAST = "fast"
    STANDARD = "standard"
    HAZARD = "hazard"
    EXTREME = "extreme"
    ULTIMATE = "ultimate"


class MatchFormat(StrEnum):
    """Single-player vs co-op Alliance match format."""

    SOLO_RAPID = "solo_rapid"
    SOLO_STANDARD = "solo_standard"
    ALLIANCE = "alliance"


class TeammateVisibility(StrEnum):
    """Controlled ablation switch for Alliance teammate observability."""

    FULL = "full"
    BLIND = "blind"


class TickRateConfig(BaseModel):
    """Logic frame-rate configuration supporting normal 30 FPS and Boss 20 FPS."""

    model_config = ConfigDict(frozen=True)

    normal_fps: int = Field(default=30, ge=10, le=60)
    boss_fps: int = Field(default=20, ge=10, le=60)
    targeting_scan_interval_frames: int = Field(default=3, ge=1, le=15)
    enable_boss_frame_drop_jitter: bool = False
    jitter_min_fps: int = Field(default=15, ge=5, le=30)


class RewardConfig(BaseModel):
    """Victory-gated cooperative-competitive reward configuration with annealed shaping.

    Cooperative gate: the team MUST clear the Final Assault (``victory=True``) before any
    adversarial Boss DPS share or MVP ranking bonus is awarded. On defeat, competitive
    bonuses are strictly zero so agents never grief teammates into a team wipe.

    Early exploration shaping (expiring-gold usage, golden merges) is scaled by
    ``shaping_scale`` (1.0 -> 0.0 over curriculum/training) so late-stage RL optimizes
    purely for Victory + Zero-Sum Boss DPS Share MVP.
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
    shaping_scale: float = Field(default=1.0, ge=0.0, le=1.0)
    shaping_merge_bonus: float = Field(default=0.08, ge=0.0)
    shaping_unspent_gold_penalty: float = Field(default=0.01, ge=0.0)


class CurriculumStage(BaseModel):
    """Single stage in the zero-prior automatic difficulty ladder."""

    model_config = ConfigDict(frozen=True)

    name: str
    match_format: MatchFormat
    difficulty: DifficultyMode
    mode_id: str | None = None
    num_seats: int = Field(default=4, ge=1, le=4)
    promote_win_rate: float = Field(default=0.55, ge=0.0, le=1.0)
    min_episodes: int = Field(default=24, ge=1)


DEFAULT_CURRICULUM_STAGES: tuple[CurriculumStage, ...] = (
    CurriculumStage(
        name="stage0_solo_rapid",
        match_format=MatchFormat.SOLO_RAPID,
        difficulty=DifficultyMode.FAST,
        mode_id="mode_single_funny",
        num_seats=1,
        promote_win_rate=0.60,
        min_episodes=24,
    ),
    CurriculumStage(
        name="stage1_alliance_standard",
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.STANDARD,
        num_seats=4,
        promote_win_rate=0.60,
        min_episodes=32,
    ),
    CurriculumStage(
        name="stage2_alliance_hazard",
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.HAZARD,
        num_seats=4,
        promote_win_rate=0.55,
        min_episodes=32,
    ),
    CurriculumStage(
        name="stage3_alliance_extreme",
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.EXTREME,
        num_seats=4,
        promote_win_rate=0.50,
        min_episodes=40,
    ),
    CurriculumStage(
        name="stage4_alliance_ultimate",
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.ULTIMATE,
        num_seats=4,
        promote_win_rate=1.0,
        min_episodes=100,
    ),
)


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
    teammate_visibility: TeammateVisibility = TeammateVisibility.FULL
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
