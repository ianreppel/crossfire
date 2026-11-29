"""Tests for the round-two repair target bounce back."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from crossfire.core.domain import Candidate, Mode
from crossfire.core.hashing import sha256_text
from crossfire.core.prompts import (
    ReviewBasisConfigurationError,
    build_reviewer_prompt,
)
from tests.fakes.transport import FakeTransport
from tests.helpers import orchestrator_for

_FINDING_IDS = ("F-1", "F-2", "F-3")


def _synthesis_with_findings(*findings: str) -> str:
    """Builds a synthesis reply whose decision accepts every named finding."""
    decision = {
        "crossfire_synthesis": {
            "attributions": [{"index": 0, "kept": list(findings), "discarded": []}],
            "notes": "kept the named findings",
        }
    }
    return json.dumps(decision, separators=(",", ":")) + "\n\nRound one answer.\n"


def _candidate() -> Candidate:
    """Returns a candidate that carries no other candidate's text."""
    return Candidate(text="Repaired candidate text", model="gen-a", round=2, index=0)


def _baseline_prompt() -> tuple[str, str]:
    """Returns today's reviewer prompt without any bounce-back arguments."""
    return build_reviewer_prompt(
        mode=Mode.RESEARCH,
        instruction="Test instruction",
        candidate=_candidate(),
    )


def test_round_one_reviewer_prompt_is_byte_identical() -> None:
    assert (
        build_reviewer_prompt(
            mode=Mode.RESEARCH,
            instruction="Test instruction",
            candidate=_candidate(),
            round_num=1,
            repair_target="a" * 64,
            accepted_findings=_FINDING_IDS,
        )
        == _baseline_prompt()
    )


def test_zero_accepted_findings_adds_no_block() -> None:
    prompt = build_reviewer_prompt(
        mode=Mode.RESEARCH,
        instruction="Test instruction",
        candidate=_candidate(),
        round_num=2,
        repair_target="b" * 64,
        accepted_findings=(),
    )

    assert prompt == _baseline_prompt()
    assert "[REPAIR TARGET]" not in prompt[1]


def test_round_two_prompt_carries_sha8_and_every_accepted_id() -> None:
    digest = sha256_text("round one synthesis")
    _, prompt = build_reviewer_prompt(
        mode=Mode.RESEARCH,
        instruction="Test instruction",
        candidate=_candidate(),
        round_num=2,
        repair_target=digest,
        accepted_findings=_FINDING_IDS,
    )

    assert "[REPAIR TARGET]" in prompt
    assert digest[:8] in prompt
    assert all(finding_id in prompt for finding_id in _FINDING_IDS)
    block = prompt.split("[REPAIR TARGET]", 1)[1]
    assert "REVIEW" not in block.upper()


def test_reviewer_prompt_refuses_a_missing_repair_target() -> None:
    with pytest.raises(ReviewBasisConfigurationError, match="round-1/synthesis.md"):
        build_reviewer_prompt(
            mode=Mode.RESEARCH,
            instruction="Test instruction",
            candidate=_candidate(),
            round_num=2,
            repair_target="",
            accepted_findings=_FINDING_IDS,
        )


async def test_missing_previous_artefact_refuses_round_two(tmp_path: Path, fake_transport: FakeTransport) -> None:
    orchestrator = orchestrator_for("Test instruction", tmp_path, branches=("en",), num_rounds=2)

    with pytest.raises(ReviewBasisConfigurationError, match="round-1/synthesis.md"):
        await orchestrator._run_round(2, _synthesis_with_findings(*_FINDING_IDS))

    assert fake_transport.requests == [], "The refusal must happen before any model call."


async def test_round_two_run_writes_and_uses_the_repair_basis(
    tmp_path: Path, fake_transport: FakeTransport
) -> None:
    fake_transport.default("generator", "reviewer", "adjudicator")
    fake_transport.queue("synthesizer", _synthesis_with_findings(*_FINDING_IDS), "Second answer.\n")
    orchestrator = orchestrator_for("Test instruction", tmp_path, branches=("en",), num_rounds=2)

    await orchestrator.run()

    source = (tmp_path / "round-1" / "synthesis.md").read_text(encoding="utf-8")
    sha8 = sha256_text(source)[:8]
    reviewer_prompts = fake_transport.texts("reviewer")
    assert "[REPAIR TARGET]" not in reviewer_prompts[0]
    repair_prompts = [prompt for prompt in reviewer_prompts if "[REPAIR TARGET]" in prompt]
    assert repair_prompts
    assert sha8 in repair_prompts[0]
    assert all(finding_id in repair_prompts[0] for finding_id in _FINDING_IDS)

    records = [
        json.loads(line) for line in (tmp_path / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    basis = next(
        record
        for record in records
        if record.get("event") == "review_basis" and record.get("round") == 2
    )
    assert basis["source_path"] == "round-1/synthesis.md"
    assert basis["source_sha8"] == sha8
    assert basis["accepted_findings"] == list(_FINDING_IDS)
