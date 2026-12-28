# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-Embedding single-GPU recipe declaration.

Imports no PyTorch or Transformers module, so planning and model listing run
without them.
"""

from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import RecipeParameters

CONTEXT = 8192
TEXT_LENGTHS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
BATCH_CAPACITIES = (1, 4, 16)


def encode_buckets(max_active: int, max_tokens: int = CONTEXT) -> tuple[tuple[int, int], ...]:
    """`(batch, tokens)` graphs whose padded size stays within `max_tokens`.

    One text of `max_tokens` and a full batch of short ones then share one
    activation scratch. A batch too wide for a length is cut to what fits.
    """
    return tuple(
        (batch, length)
        for length in TEXT_LENGTHS
        if length <= max_tokens
        for batch in sorted({min(batch, max_active, max_tokens // length) for batch in BATCH_CAPACITIES})
    )


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False, core_storage=None,
            ranks=None):
    """Load the checkpoint and capture its ENCODE graphs."""
    from ignition.preparation.bootstrap import common_preparation_kwargs

    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen3-Embedding preparation supports one local GPU")
    config = PreparationConfig(**common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs))
    return prepare_model(
        snapshot,
        config,
        progress=progress,
        core_storage=core_storage,
        model_id=plan.checkpoint.repository,
        served_model_name=plan.recipe.served_name(plan.checkpoint),
    )


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="qwen3_embedding",
    served_model_name="Qwen3-Embedding-4B",
    prepare=prepare,
    usage=usage,
    checkpoints=(
        Checkpoint(
            alias="qwen3-embedding-4b",
            repository="Qwen/Qwen3-Embedding-4B",
            revision="5cf2132abc99cad020ac570b19d031efec650f2b",
            architecture="Qwen3ForCausalLM",
            stored_bytes=8_043_548_672,
            device_bytes=8_043_548_672,
            served_model_name="Qwen3-Embedding-4B",
        ),
    ),
    context=CONTEXT,
    page_tokens=0,
    parameters=RecipeParameters(max_concurrency=16, max_concurrency_limit=16, prefill_chunk=CONTEXT),
    ranks=MappingProxyType({1: RankCosts(state_row_bytes=0, page_bytes=0, graph_bytes=2 << 30)}),
)
