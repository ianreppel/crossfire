"""Data-policy tables for prompt use and retention.

A request can only ask a gateway for controls that it supports. OpenRouter accepts per-request data-collection and
zero-retention settings, so Crossfire sets them. The OpenCode gateways publish per-model policies but expose no
per-request switch, so Crossfire refuses models whose input data may be used for training or model improvement by
default. Synthetic and Ollama Cloud state that they never train on or store API prompts, so neither needs a table.
Refuseless publishes no training or retention statement; Venice publishes four privacy modes, and the account or
model mode decides, so neither needs a per-model training table.

Sources:
- OpenCode Zen: https://opencode.ai/docs/zen/
- OpenCode Go: https://opencode.ai/docs/go/
- OpenRouter: https://openrouter.ai/docs/guides/routing/provider-selection
- Ollama Cloud: https://docs.ollama.com/cloud/faq
- Synthetic: https://synthetic.new/policies/privacy
- Refuseless: https://docs.refuseless.com/ (introduction, models, errors, authentication)
- Venice: https://venice.ai/privacy

Vendor catalogues change over time, and these tables are hand-copied snapshots.
``tests/test_drift.py`` compares the policy tables with live vendor pages when network access is available.
A mismatch fails the relevant test.
"""

from __future__ import annotations

from collections.abc import Iterable

# Wire model IDs whose input data the gateway may use for training or model improvement, restricted to models
# Crossfire can actually call. Zen lists them as exceptions to its zero-retention pledge; Go's privacy table marks
# them "Yes" for model training. Client-gated endpoints (non-OpenCode clients get FreeTierError) are tracked in
# tests/test_drift.py instead, because Crossfire can never send them.
_TRAINING_MODELS: dict[str, frozenset[str]] = {
    "opencode-zen": frozenset(
        {
            "flint-40b-free",
            "iceman-free",
            "inkling-2-small-free",
            "mimo-v2.6-flash-free",
            "nemotron-3-ultra-free",
            "nemotron-3.5-lightning-free",
            "nemotron-3.5-super-vl-free",
        }
    ),
    "opencode-go": frozenset(
        {
            "iceman-contributor-free",
            "muse-spark-1.2-contributor",
            "muse-spark-1.3-contributor",
        }
    ),
}

# Wire model IDs the gateway documents as retaining prompts, mapped to the retention it states. Go publishes the
# figure per model; every other Go model is zero-retention.
_RETENTION_MODELS: dict[str, dict[str, str]] = {
    "opencode-go": {
        "beam-free": "30 days",
        "claude-haiku-5-5": "30 days",
        "gpt-5.6-luna": "30 days",
        "gpt-6-luna": "30 days",
        "grok-4.7": "30 days",
    },
}

# Gateway-wide data-use and retention caveats that the vendor states without listing them in a per-model table.
_GATEWAY_DATA_POLICY_NOTES: dict[str, str] = {
    "opencode-zen": (
        "OpenCode Zen forwards requests for OpenAI and Anthropic models to those providers. "
        "Those providers retain the requests for 30 days. "
        "The OpenCode Zen privacy docs mention Mistral's retention policy. "
        "They do not identify which models it applies to. "
        "OpenCode Zen retains Beam Free prompts and other inputs for 30 days. "
        "It does not use those inputs for training. "
        "OpenCode Zen retains Iceman Free input data. "
        "It uses that data for model improvement. The docs do not state the retention period. "
        "OpenCode Zen retains Inkling 2 Small Free input data. "
        "It may use that data for model training. The docs do not state the retention period."
    ),
    "refuseless": (
        "Refuseless publishes no training or retention statement in its docs "
        "(introduction, models, errors, authentication)."
    ),
    "venice": (
        "Venice publishes four privacy modes on its privacy page. "
        "Private Default states that no prompt or response is stored. "
        "TEE and E2EE run in an enclave. "
        "Anonymous says the upstream provider likely saves the prompt. "
        "The account or model mode decides, not a per-model table."
    ),
}


def training_models(provider_name: str) -> frozenset[str]:
    """Returns wire IDs whose input data the gateway may use for training or model improvement."""
    return _TRAINING_MODELS.get(provider_name, frozenset())


def training_violations(provider_name: str, wire_model_ids: Iterable[str]) -> list[str]:
    """Returns an error message for each given wire ID that appears in the gateway's model data-use list.

    Gateways with no published per-model policy return nothing: OpenRouter filters the offending providers out of
    the request itself, and Synthetic states that it never trains on prompts.
    """
    offenders = sorted(set(wire_model_ids) & training_models(provider_name))
    return [
        f"{provider_name} may use input data sent to '{wire_model_id}' for training or model improvement. "
        f"Remove every model ID that resolves to '{wire_model_id}' from `[models.*]`, or set "
        f"`allow_training_models = true` under `[providers.{provider_name}]` after reviewing the gateway's terms."
        for wire_model_id in offenders
    ]


def retention_notices(provider_name: str, wire_model_ids: Iterable[str]) -> list[str]:
    """Returns a notice for each wire ID whose prompts the gateway documents as retaining."""
    retention = _RETENTION_MODELS.get(provider_name, {})
    return [
        f"{provider_name} retains prompts sent to '{wire_model_id}' for {retention[wire_model_id]}"
        for wire_model_id in sorted(set(wire_model_ids) & retention.keys())
    ]


def gateway_data_policy_note(provider_name: str) -> str:
    """Returns the gateway-wide data-use and retention note for *provider_name*, or an empty string when none exists."""
    return _GATEWAY_DATA_POLICY_NOTES.get(provider_name, "")
