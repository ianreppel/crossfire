"""Tests for failure handling."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from crossfire.core.archive import RunArchive
from crossfire.core.domain import (
    DEFAULT_PROVIDER_CONFIGURATIONS,
    Candidate,
    CrossfireConfiguration,
    LimitsConfiguration,
    Mode,
    ModelGroup,
    ProviderConfiguration,
    Review,
    RunParameters,
    SearchConfiguration,
    SynthesisResult,
    Task,
)
from crossfire.core.orchestrator import _REFUSAL_REGEX, Orchestrator, RefusalError
from crossfire.core.providers import InputBlockedError, RefusalResponseError, TruncatedResponseError
from crossfire.core.reviewers import assign_reviewers
from tests.helpers import LogCapture


class TestSynthesisFallback:
    def _orchestrator(self) -> Orchestrator:
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a",), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a", "synth-b"), context_window=32000),
            search=SearchConfiguration(enabled=False),
            limits=LimitsConfiguration(),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test"),
            num_generators=1,
            num_reviewers_per_candidate=1,
            num_rounds=1,
            dry_run=True,
            early_stop=False,
        )
        return Orchestrator(configuration, parameters)

    @pytest.mark.asyncio
    async def test_refusal_falls_back_to_the_next_synthesizer(self, clean_logger):
        orchestrator = self._orchestrator()
        calls: list[str] = []

        async def fake_synthesize(round_num, model, candidates, reviews):
            calls.append(model)
            if model == "synth-a":
                raise RefusalResponseError("refused")
            return SynthesisResult(text="merged", model=model, round=round_num)

        orchestrator._synthesize = fake_synthesize  # type: ignore[assignment]
        result = await orchestrator._run_synthesis(round_num=1, candidates=[], reviews=[])

        assert result is not None
        assert result.model == "synth-b"
        assert calls == ["synth-a", "synth-b"]

    @pytest.mark.asyncio
    async def test_all_synthesizers_failing_returns_none(self, clean_logger):
        orchestrator = self._orchestrator()

        async def fake_synthesize(round_num, model, candidates, reviews):
            raise RefusalResponseError("refused")

        orchestrator._synthesize = fake_synthesize  # type: ignore[assignment]
        result = await orchestrator._run_synthesis(round_num=1, candidates=[], reviews=[])

        assert result is None


class TestReviewerAssignment:
    def test_valid_assignment(self):
        result = assign_reviewers(
            reviewers=["r1", "r2", "r3", "r4"],
            num_candidates=2,
            num_reviewers_per_candidate=2,
            round_num=1,
        )
        assert result is not None
        assert len(result) == 2
        assigned_models = [name for group in result.values() for name in group]
        assert len(assigned_models) == len(set(assigned_models)), "Thou shalt not reuse reviewers!"

    def test_insufficient_reviewers_returns_none(self):
        result = assign_reviewers(
            reviewers=["r1", "r2"],
            num_candidates=2,
            num_reviewers_per_candidate=2,
            round_num=1,
        )
        assert result is None

    @staticmethod
    def _window(round_num: int) -> dict[int, list[str]] | None:
        return assign_reviewers(
            reviewers=["cheap-1", "cheap-2", "cheap-3", "cheap-4"],
            num_candidates=1,
            num_reviewers_per_candidate=2,
            round_num=round_num,
        )

    def test_round_window_slides_through_the_cheapest_first_pool(self):
        """Reviewers are listed cheapest-first, and the window slides one place each round."""
        assert self._window(1) == {0: ["cheap-1", "cheap-2"]}
        assert self._window(2) == {0: ["cheap-2", "cheap-3"]}
        assert self._window(3) == {0: ["cheap-3", "cheap-4"]}
        # The window wraps, so a long run reuses the pool rather than running out.
        assert self._window(4) == {0: ["cheap-4", "cheap-1"]}

    def test_zero_reviewers_yields_empty_assignment(self):
        assert (
            assign_reviewers(
                reviewers=["r1"],
                num_candidates=1,
                num_reviewers_per_candidate=0,
                round_num=1,
            )
            == {}
        )


class TestRoundFailure:
    @pytest.mark.asyncio
    async def test_incomplete_reviews_are_archived_before_round_fails(self, clean_logger, tmp_path):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a",), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test", context=""),
            num_generators=2,
            num_reviewers_per_candidate=1,
            num_rounds=1,
            dry_run=True,
        )
        capture = LogCapture()
        clean_logger.addHandler(capture)
        orchestrator = Orchestrator(configuration, parameters, archive=RunArchive(tmp_path))

        async def fake_generation(round_num, previous_synthesis):
            return [
                Candidate(text="candidate one", model="gen-a", round=round_num, index=0),
                Candidate(text="candidate two", model="gen-a", round=round_num, index=1),
            ]

        async def partial_review(round_num, candidates):
            return [Review(text="partial review", model="rev-a", round=round_num, candidate_index=0)]

        orchestrator._run_generation = fake_generation  # type: ignore[assignment]
        orchestrator._run_review = partial_review  # type: ignore[assignment]

        result = await orchestrator._run_round(1, "")

        assert result is None
        assert (tmp_path / "round-1" / "review-c0-rev-a.md").read_text() == "partial review"
        failures = [event for event in capture.records if event.get("event") == "round_failed"]
        assert failures[-1]["reason"] == "incomplete_reviews"
        assert failures[-1]["details"] == "No reviews for candidates [1]"

    @pytest.mark.asyncio
    async def test_zero_reviewers_round_proceeds_to_synthesis(self, clean_logger):
        """Reviews disabled: the coverage check does not apply and the round synthesizes."""
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a",), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test", context=""),
            num_generators=1,
            num_reviewers_per_candidate=0,
            num_rounds=1,
            dry_run=True,
        )
        capture = LogCapture()
        clean_logger.addHandler(capture)
        orchestrator = Orchestrator(configuration, parameters)

        async def fake_generation(round_num, previous_synthesis):
            return [Candidate(text="candidate one", model="gen-a", round=round_num, index=0)]

        async def fake_synthesis(round_num, candidates, reviews):
            return SynthesisResult(text="synthesized", model="synth-a", round=round_num)

        orchestrator._run_generation = fake_generation  # type: ignore[assignment]
        orchestrator._run_synthesis = fake_synthesis  # type: ignore[assignment]

        result = await orchestrator._run_round(1, "")

        assert result is not None
        assert result.synthesis_text == "synthesized"
        failures = [event for event in capture.records if event.get("event") == "round_failed"]
        assert failures == []

    @pytest.mark.asyncio
    async def test_consecutive_round_failures_abort_run(self, clean_logger):
        """Uses 3 reviewers for a 2*2=4 requirement to force runtime failures (bypasses validation)."""
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a", "gen-b"), context_window=16000),
            reviewers=ModelGroup(
                names=("rev-a", "rev-b", "rev-c"),
                context_window=16000,
            ),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
            limits=LimitsConfiguration(),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test", context=""),
            num_generators=2,
            num_reviewers_per_candidate=2,
            num_rounds=3,
            dry_run=True,
        )

        capture = LogCapture()
        clean_logger.addHandler(capture)

        # Bypass upfront validation (which catches the pool-size mismatches)
        # to exercise the runtime consecutive-failure abort path.
        orchestrator = Orchestrator(configuration, parameters)
        previous: str = ""
        for round_num in range(1, parameters.num_rounds + 1):
            orchestrator._progress.on_round_start(round_num, parameters.num_rounds)
            result = await orchestrator._run_round(round_num, previous)
            if result is not None:
                orchestrator._consecutive_round_failures = 0
                previous = result.synthesis_text
            else:
                orchestrator._consecutive_round_failures += 1
                if orchestrator._consecutive_round_failures >= 2:
                    break

        assert orchestrator._consecutive_round_failures >= 2

        round_failures = [e for e in capture.records if e.get("event") == "round_failed"]
        assert len(round_failures) >= 2
        assert all(rf["reason"] == "insufficient_reviewers" for rf in round_failures)

    async def test_cross_group_overlap_succeeds(self, clean_logger):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a", "gen-b"), context_window=16000),
            reviewers=ModelGroup(names=("gen-a", "rev-b", "rev-c", "rev-d"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test", context=""),
            num_generators=1,
            num_reviewers_per_candidate=1,
            num_rounds=3,
            dry_run=True,
        )

        orchestrator = Orchestrator(configuration, parameters)
        result = await orchestrator.run()

        assert result.strip(), "If it's empty, something went horribly wrong!"


class TestConfigurationValidation:
    def test_insufficient_reviewer_pool_fails_validation(self):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a",), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
        )
        errors = configuration.validate(num_generators=2, num_reviewers_per_candidate=2)
        assert any("reviewer" in e.lower() for e in errors)

    def test_valid_configuration_passes(self):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
        )
        errors = configuration.validate(num_generators=1, num_reviewers_per_candidate=2)
        assert errors == []

    def test_no_generators_fails(self):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=(), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
        )
        errors = configuration.validate(num_generators=1, num_reviewers_per_candidate=2)
        assert any("generator" in e.lower() for e in errors)

    def test_no_synthesizer_fails(self):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b"), context_window=16000),
            synthesizer=ModelGroup(names=(), context_window=32000),
        )
        errors = configuration.validate(num_generators=1, num_reviewers_per_candidate=2)
        assert any("synthesizer" in e.lower() for e in errors)

    def test_provider_without_base_url_fails(self):
        configuration = CrossfireConfiguration(
            provider="acme",
            providers=(ProviderConfiguration(name="acme", base_url="", api_key_env="ACME_API_KEY"),),
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
        )
        errors = configuration.validate(num_generators=1, num_reviewers_per_candidate=2)
        assert any("base_url" in error for error in errors)

    def test_unconfigured_prefix_remains_in_model_id(self) -> None:
        # Only configured provider names before the first colon pin a model to a gateway.
        # An unconfigured prefix remains in the model ID, so validation accepts that ID.
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("opencodego:glm-5.3",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
        )
        errors = configuration.validate(num_generators=1, num_reviewers_per_candidate=2)
        assert not any("prefix" in error for error in errors)

    def test_configured_provider_prefix_passes(self):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("openrouter:perplexity/sonar-pro",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
        )
        errors = configuration.validate(num_generators=1, num_reviewers_per_candidate=2)
        assert not any("prefix" in error for error in errors)


class TestShouldStopEarly:
    def test_empty_reviews_never_stop(self):
        assert Orchestrator._should_stop_early([]) is False

    def test_material_severity_keeps_going(self):
        review = Review(text="SEVERITY: material\nWEAKNESSES: -", model="rev-a", round=1, candidate_index=0)
        assert Orchestrator._should_stop_early([review]) is False

    def test_weaknesses_below_threshold_stops(self):
        review = Review(text="STRENGTHS: solid", model="rev-a", round=1, candidate_index=0)
        assert Orchestrator._should_stop_early([review], threshold=1) is True


class TestSynthesisRegression:
    def test_refusal_phrase_is_regression(self):
        previous = "A detailed analysis with citations [1][2][3]." * 20
        current = "I must be transparent about a limitation."
        assert Orchestrator._is_synthesis_regression(previous, current) is True

    def test_length_drop_is_regression(self):
        previous = "Substantive content. " * 200
        current = "Brief meta-commentary."
        assert Orchestrator._is_synthesis_regression(previous, current) is True

    def test_similar_length_not_regression(self):
        previous = "Substantive content. " * 50
        current = "Different but equally substantive. " * 50
        assert Orchestrator._is_synthesis_regression(previous, current) is False

    def test_empty_previous_never_regression(self):
        current = "Short output."
        assert Orchestrator._is_synthesis_regression("", current) is False

    def test_modest_trim_not_regression(self):
        previous = "Content here. " * 100
        current = "Content here. " * 60
        assert Orchestrator._is_synthesis_regression(previous, current) is False


class TestRefusalDetection:
    @pytest.mark.parametrize(
        "text",
        [
            "I must be transparent about a significant limitation: the search results are insufficient.",
            "I cannot fulfill the detailed quantitative comparative analysis without better sources.",
            "I'm unable to fulfill this request given the available information.",
            "The data is insufficient for the analysis to support this kind of comparison.",
            "Would you like me to search for more specialized sources?",
            "I appreciate the detailed instructions, but the sources lack depth.",
        ],
    )
    def test_refusal_phrases_detected(self, text: str):
        assert _REFUSAL_REGEX.search(text[:500]) is not None

    @pytest.mark.parametrize(
        "text",
        [
            "Surface codes dominate superconducting QEC implementations due to compatibility.",
            "The error threshold for surface codes is approximately 1%.",
            "Transparent reporting of results is essential in quantum computing research.",
        ],
    )
    def test_legitimate_content_not_flagged(self, text: str):
        assert _REFUSAL_REGEX.search(text[:500]) is None

    @pytest.mark.asyncio
    async def test_refusal_triggers_replacement_generator(self, clean_logger):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a", "gen-b"), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b", "rev-c"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
            limits=LimitsConfiguration(),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test"),
            num_generators=1,
            num_reviewers_per_candidate=2,
            num_rounds=1,
            dry_run=True,
        )

        capture = LogCapture()
        clean_logger.addHandler(capture)

        orchestrator = Orchestrator(configuration, parameters)
        original_generate = orchestrator._generate_candidate
        call_count: int = 0

        async def _mock_generate(round_num, index, model, previous_synthesis):
            nonlocal call_count
            call_count += 1
            if model == "gen-a":
                raise RefusalError("gen-a refused")
            return await original_generate(round_num, index, model, previous_synthesis)

        orchestrator._generate_candidate = _mock_generate  # type: ignore[assignment]
        result = await orchestrator.run()

        assert result.strip(), "Replacement generator should have produced output"
        assert call_count == 2
        dropped = [e for e in capture.records if e.get("event") == "model_dropped" and e.get("reason") == "refusal"]
        assert len(dropped) == 1

    @pytest.mark.asyncio
    async def test_truncation_triggers_replacement_generator(self, clean_logger):
        """A truncated output swaps the generator like a refusal does, with the billed model in the event."""
        configuration = CrossfireConfiguration(
            providers=tuple(
                replace(provider, model_ids=(("gen-a", "wire-gen-a"),)) if provider.name == "opencode-zen" else provider
                for provider in DEFAULT_PROVIDER_CONFIGURATIONS
            ),
            generators=ModelGroup(names=("gen-a", "gen-b"), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b", "rev-c"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
            limits=LimitsConfiguration(),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test"),
            num_generators=1,
            num_reviewers_per_candidate=2,
            num_rounds=1,
            dry_run=True,
        )

        capture = LogCapture()
        clean_logger.addHandler(capture)

        orchestrator = Orchestrator(configuration, parameters)
        original_generate = orchestrator._generate_candidate
        call_count: int = 0

        async def _mock_generate(round_num, index, model, previous_synthesis):
            nonlocal call_count
            call_count += 1
            if model == "gen-a":
                raise TruncatedResponseError("gen-a ran out of output budget")
            return await original_generate(round_num, index, model, previous_synthesis)

        orchestrator._generate_candidate = _mock_generate  # type: ignore[assignment]
        result = await orchestrator.run()

        assert result.strip(), "Replacement generator should have produced output"
        assert call_count == 2
        dropped = [e for e in capture.records if e.get("event") == "model_dropped" and e.get("reason") == "truncated"]
        assert len(dropped) == 1
        assert dropped[0]["wire_model_id"] == "wire-gen-a"

    @pytest.mark.asyncio
    async def test_blocked_input_triggers_replacement_generator(self, clean_logger):
        """A gateway input filter block swaps the generator and records input_blocked with the billed model."""
        configuration = CrossfireConfiguration(
            providers=tuple(
                replace(provider, model_ids=(("gen-a", "wire-gen-a"),)) if provider.name == "refuseless" else provider
                for provider in DEFAULT_PROVIDER_CONFIGURATIONS
            ),
            provider="refuseless",
            generators=ModelGroup(names=("gen-a", "gen-b"), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b", "rev-c"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
            limits=LimitsConfiguration(),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test"),
            num_generators=1,
            num_reviewers_per_candidate=2,
            num_rounds=1,
            dry_run=True,
        )

        capture = LogCapture()
        clean_logger.addHandler(capture)

        orchestrator = Orchestrator(configuration, parameters)
        original_generate = orchestrator._generate_candidate
        call_count: int = 0

        async def _mock_generate(round_num, index, model, previous_synthesis):
            nonlocal call_count
            call_count += 1
            if model == "gen-a":
                raise InputBlockedError("wire-gen-a")
            return await original_generate(round_num, index, model, previous_synthesis)

        orchestrator._generate_candidate = _mock_generate  # type: ignore[assignment]
        result = await orchestrator.run()

        assert result.strip(), "Replacement generator should have produced output"
        assert call_count == 2
        dropped = [
            e for e in capture.records if e.get("event") == "model_dropped" and e.get("reason") == "input_blocked"
        ]
        assert len(dropped) == 1
        assert dropped[0]["wire_model_id"] == "wire-gen-a"

    @pytest.mark.asyncio
    async def test_synthesis_regression_carries_forward_previous(self, clean_logger):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b", "rev-c"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
            limits=LimitsConfiguration(),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test"),
            num_generators=1,
            num_reviewers_per_candidate=2,
            num_rounds=2,
            dry_run=True,
            early_stop=False,
        )

        capture = LogCapture()
        clean_logger.addHandler(capture)

        orchestrator = Orchestrator(configuration, parameters)
        original_synthesis = orchestrator._run_synthesis

        async def _mock_synthesis(round_num, candidates, reviews):
            if round_num == 2:
                return SynthesisResult(
                    text="I must be transparent about a limitation: the sources are insufficient.",
                    model="synth-a",
                    round=round_num,
                )
            return await original_synthesis(round_num, candidates, reviews)

        orchestrator._run_synthesis = _mock_synthesis  # type: ignore[assignment]
        result = await orchestrator.run()

        assert "I must be transparent" not in result
        assert result.strip(), "Should have carried forward round 1 synthesis"
        regressions = [e for e in capture.records if e.get("event") == "synthesis_regression"]
        assert len(regressions) == 1
        assert regressions[0]["round"] == 2

    @pytest.mark.asyncio
    async def test_length_regression_carries_forward_previous(self, clean_logger):
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b", "rev-c"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
            limits=LimitsConfiguration(),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test"),
            num_generators=1,
            num_reviewers_per_candidate=2,
            num_rounds=2,
            dry_run=True,
            early_stop=False,
        )

        capture = LogCapture()
        clean_logger.addHandler(capture)

        orchestrator = Orchestrator(configuration, parameters)
        original_synthesis = orchestrator._run_synthesis

        async def _mock_synthesis(round_num, candidates, reviews):
            if round_num == 2:
                return SynthesisResult(
                    text="Critical analysis: sources are inadequate for comparison.",
                    model="synth-a",
                    round=round_num,
                )
            return await original_synthesis(round_num, candidates, reviews)

        orchestrator._run_synthesis = _mock_synthesis  # type: ignore[assignment]
        result = await orchestrator.run()

        assert "sources are inadequate" not in result
        assert result.strip(), "Should have carried forward round 1 synthesis"
        regressions = [e for e in capture.records if e.get("event") == "synthesis_regression"]
        assert len(regressions) == 1


class TestReviewerReplacement:
    @pytest.mark.asyncio
    async def test_truncated_reviewer_is_replaced(self, clean_logger):
        """Reviewer-side replaceable errors (truncation, refusal) swap in a spare reviewer."""
        configuration = CrossfireConfiguration(
            generators=ModelGroup(names=("gen-a",), context_window=16000),
            reviewers=ModelGroup(names=("rev-a", "rev-b"), context_window=16000),
            synthesizer=ModelGroup(names=("synth-a",), context_window=32000),
            search=SearchConfiguration(enabled=False),
            limits=LimitsConfiguration(),
        )
        parameters = RunParameters(
            mode=Mode.RESEARCH,
            task=Task(instruction="Test"),
            num_generators=1,
            num_reviewers_per_candidate=1,
            num_rounds=1,
            dry_run=True,
        )

        capture = LogCapture()
        clean_logger.addHandler(capture)

        orchestrator = Orchestrator(configuration, parameters)

        async def fake_review(*, model, system_prompt, user_prompt_raw, candidate, round_num):
            if model == "rev-a":
                raise TruncatedResponseError("rev-a ran out of output budget")
            return "substantive review"

        orchestrator._review = fake_review  # type: ignore[assignment]
        candidate = Candidate(text="candidate", model="gen-a", round=1, index=0)
        review = await orchestrator._review_candidate(
            round_num=1,
            candidate=candidate,
            reviewer_model="rev-a",
            all_reviewer_names=["rev-a", "rev-b"],
            assigned_reviewers={"rev-a"},
            replacement_claim_lock=asyncio.Lock(),
        )

        assert review.model == "rev-b"
        retries = [
            e for e in capture.records if e.get("event") == "retry" and "replacing with rev-b" in e.get("reason", "")
        ]
        assert len(retries) == 1
