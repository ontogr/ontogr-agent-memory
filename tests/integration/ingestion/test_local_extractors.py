"""The local entity extractors: GLiNER, spaCy, composite and fallback."""

from collections.abc import Sequence

import pytest

from ontogr_mem.errors import AgentMemoryError
from ontogr_mem.ingestion.extractors import (
    CompositeExtractor,
    EntityExtractor,
    EscalationThresholds,
    Extracted,
    FallbackExtractor,
    GLiNERExtractor,
    RawSpan,
    SpacyExtractor,
    Trigger,
)
from ontogr_mem.ingestion.extractors.types import (
    UNKNOWN_TYPE_ID,
    EntityType,
    ExtractedEntity,
    Method,
    TypeCatalog,
)
from ontogr_mem.models.episodes import Episode
from tests.support.episodes import make_episode


TEXT = "Ana uses Postgres. Ana likes Postgres."


def catalog() -> TypeCatalog:
    """Return a catalog of Person (0), Database (1) and Company (2)."""
    return TypeCatalog(
        [EntityType(0, "Person"), EntityType(1, "Database"), EntityType(2, "Company")],
        [],
    )


def text_episode(text: str, episode_id: str = "ep1") -> Episode:
    """Build a message episode with the given text."""
    return make_episode(episode_id, content=text)


class FakeGliner:
    """Mimics `GLiNER.predict_entities` with fixed hits."""

    def __init__(self, hits: Sequence[RawSpan]) -> None:
        """Keep the hits to return."""
        self.hits = list(hits)

    def predict_entities(
        self, text: str, labels: list[str], threshold: float
    ) -> list[dict[str, object]]:
        """Return the hits scoring at least `threshold`."""
        return [
            {
                "start": h.start,
                "end": h.end,
                "text": h.text,
                "label": h.label,
                "score": h.score,
            }
            for h in self.hits
            if h.score >= threshold
        ]


class FakeEnt:
    """A spaCy entity."""

    def __init__(self, text: str, label: str, start: int) -> None:
        """Create the entity."""
        self.text, self.label_ = text, label
        self.start_char, self.end_char = start, start + len(text)


class FakeNlp:
    """A spaCy pipeline that returns fixed entities."""

    def __init__(self, ents: list[FakeEnt]) -> None:
        """Keep the entities."""
        self.ents = ents

    def __call__(self, text: str) -> "FakeNlp":
        """Return a doc with the entities."""
        return self


class FakeModelExtractor(EntityExtractor):
    """Stands in for the language model with a fixed entity list."""

    def __init__(self, *entities: tuple[str, int, float]) -> None:
        """Keep the (name, type_id, confidence) entities to return."""
        self.entities = entities

    async def extract(
        self,
        episode: Episode,
        types: TypeCatalog,
        previous: Sequence[Episode] = (),
    ) -> Extracted:
        """Return the fixed entities with their mentions in the episode text."""
        found = []
        for n, (name, type_id, confidence) in enumerate(self.entities):
            start = episode.content.find(name)
            found.append(
                ExtractedEntity(
                    local_id=f"m{n}",
                    name=name,
                    type_id=type_id,
                    confidence=confidence,
                    method=Method.LLM,
                    episode_id=episode.uuid,
                    spans=((start, start + len(name)),) if start >= 0 else (),
                )
            )
        return Extracted(found)


class FailingExtractor(EntityExtractor):
    """An extractor that always raises the given error."""

    def __init__(self, error: Exception) -> None:
        """Keep the error."""
        self.error = error

    async def extract(
        self,
        episode: Episode,
        types: TypeCatalog,
        previous: Sequence[Episode] = (),
    ) -> Extracted:
        """Raise the error."""
        raise self.error


def gliner(*hits: RawSpan) -> GLiNERExtractor:
    """Build a GLiNER extractor over fixed hits."""
    return GLiNERExtractor(model=FakeGliner(hits))


class TestGLiNERExtractor:
    """Behavior of GLiNERExtractor over a fake model."""

    async def test_types_by_score_and_groups_repeat_mentions(self):
        """Scores at the threshold are typed, lower ones Unknown, repeats grouped."""
        extractor = gliner(
            RawSpan(0, 3, "Ana", "Person", 0.9),
            RawSpan(19, 22, "Ana", "Person", 0.95),
            RawSpan(9, 17, "Postgres", "Database", 0.6),
        )

        result = await extractor.extract(text_episode(TEXT), catalog())

        by_name = {e.name: e for e in result.entities}
        assert by_name["Ana"].type_id == 0
        assert by_name["Ana"].spans == ((0, 3), (19, 22))
        assert by_name["Ana"].confidence == 0.95
        assert by_name["Ana"].method is Method.GLINER
        assert by_name["Postgres"].type_id == UNKNOWN_TYPE_ID

    async def test_ignores_scores_below_the_floor(self):
        """A weak hit is not an entity."""
        result = await gliner(RawSpan(0, 3, "Ana", "Person", 0.2)).extract(
            text_episode(TEXT), catalog()
        )

        assert result.entities == []

    async def test_discards_a_span_that_does_not_match_the_text(self):
        """Offsets pointing at other text are discarded."""
        result = await gliner(RawSpan(0, 3, "Bob", "Person", 0.99)).extract(
            text_episode(TEXT), catalog()
        )

        assert result.entities == []


class TestSpacyExtractor:
    """Behavior of SpacyExtractor over a fake pipeline."""

    async def test_maps_labels_and_skips_unmapped_ones(self):
        """Person maps to the catalog; a label the catalog lacks is skipped."""
        nlp = FakeNlp([FakeEnt("Ana", "PERSON", 0), FakeEnt("Paris", "GPE", 30)])

        result = await SpacyExtractor(nlp=nlp).extract(
            text_episode(TEXT + " Paris"), catalog()
        )

        assert [(e.name, e.type_id, e.method) for e in result.entities] == [
            ("Ana", 0, Method.SPACY)
        ]


class TestCompositeExtractor:
    """Behavior of CompositeExtractor."""

    async def test_earlier_member_wins_the_type_and_fills_gaps_from_later_ones(self):
        """An Unknown type from the first member is filled by the second."""
        first = gliner(RawSpan(0, 3, "Ana", "Person", 0.6))
        second = SpacyExtractor(nlp=FakeNlp([FakeEnt("Ana", "PERSON", 0)]))

        result = await CompositeExtractor([first, second]).extract(
            text_episode("Ana joined Acme."), catalog()
        )

        (entity,) = result.entities
        assert (entity.name, entity.type_id, entity.method) == ("Ana", 0, Method.GLINER)

    async def test_longer_span_with_a_content_word_replaces_the_fragment(self):
        """`Paris Observatory` replaces `Paris`."""
        first = gliner(RawSpan(11, 16, "Paris", "Company", 0.9))
        second = gliner(RawSpan(11, 28, "Paris Observatory", "Company", 0.9))

        result = await CompositeExtractor([first, second]).extract(
            text_episode("We visited Paris Observatory."), catalog()
        )

        assert [e.name for e in result.entities] == ["Paris Observatory"]

    async def test_article_only_extension_keeps_the_earlier_entity(self):
        """`the Paris` does not replace `Paris`."""
        first = gliner(RawSpan(15, 20, "Paris", "Company", 0.9))
        second = gliner(RawSpan(11, 20, "the Paris", "Company", 0.9))

        result = await CompositeExtractor([first, second]).extract(
            text_episode("We visited the Paris today."), catalog()
        )

        assert [e.name for e in result.entities] == ["Paris"]

    async def test_a_partial_overlap_keeps_both_entities(self):
        """`Dr. Ana` and `Ana Smith` overlap without containing each other."""
        first = gliner(RawSpan(0, 7, "Dr. Ana", "Person", 0.9))
        second = gliner(RawSpan(4, 13, "Ana Smith", "Person", 0.9))

        result = await CompositeExtractor([first, second]).extract(
            text_episode("Dr. Ana Smith"), catalog()
        )

        assert [e.name for e in result.entities] == ["Dr. Ana", "Ana Smith"]

    async def test_skips_a_member_that_fails_unexpectedly(self):
        """Other members still contribute."""
        good = gliner(RawSpan(0, 3, "Ana", "Person", 0.9))

        result = await CompositeExtractor(
            [FailingExtractor(RuntimeError("boom")), good]
        ).extract(text_episode("Ana"), catalog())

        assert [e.name for e in result.entities] == ["Ana"]

    async def test_library_failures_propagate(self):
        """A library failure ends the episode instead of being skipped."""
        good = gliner(RawSpan(0, 3, "Ana", "Person", 0.9))
        failure = AgentMemoryError("down")

        with pytest.raises(AgentMemoryError):
            await CompositeExtractor([FailingExtractor(failure), good]).extract(
                text_episode("Ana"), catalog()
            )

    async def test_raises_the_first_error_when_every_member_fails(self):
        """No member left means the episode fails."""
        with pytest.raises(RuntimeError, match="boom"):
            await CompositeExtractor([FailingExtractor(RuntimeError("boom"))]).extract(
                text_episode("Ana"), catalog()
            )

    async def test_reports_triggers_for_a_weak_result(self):
        """No entities in a long text trips the density trigger."""
        text = "word " * 1000
        thresholds = EscalationThresholds(domain_terms=frozenset({"word"}))

        result = await CompositeExtractor([gliner()], thresholds=thresholds).extract(
            text_episode(text), catalog()
        )

        assert result.triggers == (
            Trigger.TOO_FEW_ENTITIES,
            Trigger.DOMAIN_TERM_UNCOVERED,
        )

    async def test_too_few_entities_fires_for_a_text_length_that_is_not_round(self):
        """A 900 character text calls for 2.7 entities, so two are too few."""
        text = "Ana Bo Cy " + "x" * 890
        cheap = gliner(
            RawSpan(0, 3, "Ana", "Person", 0.9),
            RawSpan(4, 6, "Bo", "Person", 0.9),
        )

        result = await CompositeExtractor([cheap]).extract(
            text_episode(text), catalog()
        )

        assert result.triggers == (Trigger.TOO_FEW_ENTITIES,)


class TestFallbackExtractor:
    """Behavior of FallbackExtractor."""

    TEXT = "Ana joined Acme and Postgres."

    async def test_does_not_call_the_model_when_the_cheap_pass_is_good(self):
        """No trigger means one pass only."""
        model = FailingExtractor(RuntimeError("model must not run"))
        cheap = gliner(RawSpan(0, 3, "Ana", "Person", 0.9))

        result = await FallbackExtractor(cheap, model).extract(
            text_episode("Ana"), catalog()
        )

        assert [e.name for e in result.entities] == ["Ana"]

    async def test_the_model_entity_wins_and_untouched_cheap_entities_survive(self):
        """The model is merged first, so it keeps the type for the same name."""
        cheap = gliner(
            RawSpan(0, 3, "Ana", "Person", 0.6),
            RawSpan(20, 28, "Postgres", "Database", 0.9),
        )
        thresholds = EscalationThresholds(max_unknown_share=0.4)
        model = FakeModelExtractor(("Ana", 0, 0.95))

        result = await FallbackExtractor(cheap, model, thresholds=thresholds).extract(
            text_episode(self.TEXT), catalog()
        )

        assert [(e.name, e.type_id, e.method) for e in result.entities] == [
            ("Ana", 0, Method.LLM),
            ("Postgres", 1, Method.GLINER),
        ]
        assert result.triggers == ()

    async def test_a_partially_overlapping_cheap_entity_survives_the_merge(self):
        """The cheap entity the model only partly covers is kept."""
        cheap = gliner(RawSpan(0, 7, "Dr. Ana", "Person", 0.9))
        model = FakeModelExtractor(("Ana Smith", 0, 0.9))
        thresholds = EscalationThresholds(min_entities_per_1k_chars=1000)

        result = await FallbackExtractor(cheap, model, thresholds=thresholds).extract(
            text_episode("Dr. Ana Smith"), catalog()
        )

        assert [(e.name, e.method) for e in result.entities] == [
            ("Ana Smith", Method.LLM),
            ("Dr. Ana", Method.GLINER),
        ]

    async def test_the_model_runs_when_the_cheap_pass_finds_too_few_entities(self):
        """A 900 character text needs three entities, so two escalate."""
        text = "Ana Bo Cy " + "x" * 890
        cheap = gliner(
            RawSpan(0, 3, "Ana", "Person", 0.9),
            RawSpan(4, 6, "Bo", "Person", 0.9),
        )
        model = FakeModelExtractor(("Cy", 0, 0.9))

        result = await FallbackExtractor(cheap, model).extract(
            text_episode(text), catalog()
        )

        assert [e.name for e in result.entities] == ["Cy", "Ana", "Bo"]

    async def test_only_on_limits_which_triggers_escalate(self):
        """A trigger outside `only_on` does not call the model."""
        model = FailingExtractor(RuntimeError("model must not run"))
        cheap = gliner(RawSpan(0, 3, "Ana", "Person", 0.6))
        extractor = FallbackExtractor(
            cheap,
            model,
            thresholds=EscalationThresholds(max_unknown_share=0.4),
            only_on=frozenset({Trigger.TOO_FEW_ENTITIES}),
        )

        result = await extractor.extract(text_episode("Ana"), catalog())

        assert result.entities[0].type_id == UNKNOWN_TYPE_ID
        assert result.triggers == (Trigger.HIGH_UNKNOWN_SHARE,)
