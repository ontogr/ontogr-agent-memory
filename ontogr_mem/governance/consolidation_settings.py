"""Settings of the consolidation task: feedback weights, importance and archiving.

Environment variables use the prefix ``MEMORY_CONSOLIDATION_`` and the delimiter
``__`` between a section and its field, for example
``MEMORY_CONSOLIDATION_PRUNE__ARCHIVE_BELOW``. Every default below is an unmeasured
starting point and should be tuned on real data.
"""

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class FeedbackSettings(BaseModel):
    """Streaming feedback weights and their decay toward neutral.

    Attributes:
        alpha: Share of the gap to a rating that one feedback score closes.
            Unmeasured.
        decay_beta: Fraction of the distance to neutral lost per idle day.
            Unmeasured.
    """

    model_config = ConfigDict(frozen=True)

    alpha: float = Field(default=0.1, ge=0.0, le=1.0)
    decay_beta: float = Field(default=0.02, ge=0.0, le=1.0)


class ScoringSettings(BaseModel):
    """Importance as a weighted sum of recency, frequency and salience.

    Attributes:
        w_recency: Weight of the recency term. Unmeasured.
        w_frequency: Weight of the frequency term. Unmeasured.
        w_salience: Weight of the salience term. Unmeasured.
        half_life_days: Days after which recency halves. Unmeasured.
        frequency_cap: Access count at which frequency reaches 1.0. Unmeasured.
        degree_cap: Graph degree at which the degree part of salience caps.
            Unmeasured.
    """

    model_config = ConfigDict(frozen=True)

    w_recency: float = 0.4
    w_frequency: float = 0.3
    w_salience: float = 0.3
    half_life_days: float = Field(default=30.0, gt=0)
    frequency_cap: int = Field(default=20, ge=1)
    degree_cap: int = Field(default=10, ge=1)


class PruneSettings(BaseModel):
    """Which low-importance facts a non-dry run archives.

    Attributes:
        archive_below: Importance under which a fact is archived. Unmeasured.
        min_age_days: Minimum age of a fact before it can be archived. Unmeasured.
    """

    model_config = ConfigDict(frozen=True)

    archive_below: float = Field(default=0.15, ge=0.0, le=1.0)
    min_age_days: float = Field(default=30.0, ge=0)


class ReflectionSettings(BaseModel):
    """Lesson distillation from session episodes.

    Attributes:
        min_helpfulness: Mean feedback of the facts that cite an episode below
            which the episode is not distilled. Episodes without rated facts are
            always distilled. Unmeasured.
        batch_size: Episodes per curator call. Unmeasured.
        auto_accept: Store lessons the writer accepts as accepted, not pending.
    """

    model_config = ConfigDict(frozen=True)

    min_helpfulness: float = Field(default=0.0, ge=0.0, le=1.0)
    batch_size: int = Field(default=6, ge=1)
    auto_accept: bool = False


class ConsolidationSettings(BaseSettings):
    """All consolidation settings in one place.

    Attributes:
        feedback: Feedback weight update and decay.
        scoring: Importance terms.
        prune: Archiving threshold and minimum age.
        reflection: Lesson distillation from session episodes.
    """

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_CONSOLIDATION_",
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
        frozen=True,
    )

    feedback: FeedbackSettings = Field(default_factory=FeedbackSettings)
    scoring: ScoringSettings = Field(default_factory=ScoringSettings)
    prune: PruneSettings = Field(default_factory=PruneSettings)
    reflection: ReflectionSettings = Field(default_factory=ReflectionSettings)
