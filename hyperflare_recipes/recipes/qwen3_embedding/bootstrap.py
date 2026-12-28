# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Graph capture and serving metadata of a Qwen3-Embedding core."""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

from ignition.components.capacity import request_capacity
from ignition.components.completion import COMPLETION_FRAMES
from ignition.parameters import RecipeParameters
from ignition.preparation import contract, runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.encode import encode_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import PromptEncoder, frontend_assets, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
import torch
import torch.nn as nn

from .model import Qwen3TextEncoder
from .recipe import RECIPE, encode_buckets

INPUTS = (
    "row_slot_ids", "row_generations", "live_rows", "query_lengths", "token_ids", "positions", "shared_prefix_length",
)
RECORD_FIELDS = 17
FINISHED = 2


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: RecipeParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0


class PreparationSession:
    """The session lifecycle `PreparedModel` drives; a stateless core holds nothing in it."""

    def freeze(self):
        pass

    def close(self):
        pass


def output_name(batch):
    return f"embedding_b{batch}"


def allocate_buffers(slots, max_tokens, batches, dimension, device):
    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=dtype, device=device)

    buffers = {
        "frame_index": zeros((1,), torch.int32),
        "submission_sequence": zeros((1,), torch.int64),
        "completion_records": zeros((COMPLETION_FRAMES, slots, RECORD_FIELDS), torch.int64),
        "row_slot_ids": torch.full((slots,), -1, dtype=torch.int32, device=device),
        "row_generations": zeros((slots,), torch.int64),
        "live_rows": zeros((1,), torch.int32),
        "query_lengths": zeros((slots,), torch.int32),
        "token_ids": zeros((max_tokens,), torch.int32),
        "positions": zeros((max_tokens,), torch.int32),
        "shared_prefix_length": zeros((1,), torch.int32),
    }
    # Helios reads an output whole and requires its rows to equal the graph's batch capacity.
    for batch in batches:
        buffers[output_name(batch)] = zeros((batch, dimension), torch.float32)
    return buffers


class EncodeGraph(nn.Module):
    """One `(batch, tokens)` ENCODE graph over the shared execution buffers."""

    def __init__(self, encoder, buffers, batch, tokens):
        super().__init__()
        self.encoder = encoder
        self.execution = buffers
        self.batch, self.tokens = batch, tokens
        slots = buffers["completion_records"].shape[1]
        device = buffers["frame_index"].device
        self.register_buffer("rows", torch.arange(batch, device=device), persistent=False)
        self.register_buffer("slots", torch.arange(slots, device=device), persistent=False)

    def forward(self):
        execution, batch = self.execution, self.batch
        slot_ids = execution["row_slot_ids"][:batch].long()
        active = (self.rows < execution["live_rows"]) & (slot_ids >= 0)
        lengths = execution["query_lengths"][:batch].long().clamp(0, self.tokens) * active
        packed = execution["token_ids"][:batch * self.tokens].long()
        execution[output_name(batch)].copy_(self.encoder(packed, lengths, self.tokens) * active.unsqueeze(1))
        self.complete(slot_ids, active, lengths)

    def complete(self, slot_ids, active, lengths):
        """Write the 17-word `CompletionRecord` of every active row; other slots are zeroed."""
        execution = self.execution
        zero = torch.zeros_like(lengths)
        absent = zero - 1
        records = torch.stack((
            execution["row_generations"][:self.batch],
            execution["submission_sequence"].expand(self.batch),
            lengths,        # consumed_tokens
            zero,           # generated_tokens
            absent,         # token_id
            zero + FINISHED,
            zero, zero,     # error_code, reserved
            zero, zero, zero, zero,  # emitted_count, offered_drafts, accepted_drafts, copy_offered_mask
            absent,         # model_reserved
            zero, zero,     # draft_cache_consumed, reserved
            zero + 1,       # verification_width
            absent,         # tokens[0]
        ), dim=-1)
        owned = active.unsqueeze(1) & (slot_ids.unsqueeze(1) == self.slots)
        frame = (owned.unsqueeze(2) * records.unsqueeze(1)).sum(0, keepdim=True)
        execution["completion_records"].index_copy_(0, execution["frame_index"].long(), frame)


def graph_signatures(buckets):
    return {
        f"encode_b{batch}_t{tokens}": GraphSignature(
            kind="encode", batch_capacity=batch, token_capacity=tokens, packed_token_capacity=batch * tokens,
            inputs=INPUTS, output_bindings=(OutputReadback(output_name(batch), rank_zero_only=True),))
        for batch, tokens in buckets
    }


def serving_config(snapshot, signatures, *, vocabulary, end_token, max_tokens, max_active, model_id,
                   served_model_name):
    """Serving metadata of the captured catalog; every text ends with `end_token`."""
    outputs = {
        name: [contract.output_binding(output_name(signature.batch_capacity), pb.EMBEDDING_F32,
                                       default_variant=index == 0)]
        for index, (name, signature) in enumerate(signatures.items())
    }
    model_contract = contract.model_contract(
        vocabulary=0,
        input_vocabulary=vocabulary,
        graphs=contract.graph_contracts(signatures, {"encode": contract.encode_inputs()}, continuation=None,
                                        outputs=outputs),
        frontend=contract.encode_frontend(single_suffix_tokens=(end_token,), allow_pretokenized=True),
    )
    assets = frontend_assets(snapshot, prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT)
    identity = hashlib.sha256(json.dumps(
        [model_id, assets["tokenizer"]["sha256"], end_token, sorted(signatures)]).encode()).hexdigest()
    return encode_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=max_tokens,
        frontend=prepare_frontend(snapshot, prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT),
        assets=assets,
        max_active=max_active,
        served_names=(served_model_name,),
    )


def end_token_id(snapshot):
    """The token the checkpoint's own tokenizer closes a text with, whose hidden state is the embedding."""
    from tokenizers import Tokenizer

    ids = Tokenizer.from_file(str(Path(snapshot) / "tokenizer.json")).encode("").ids
    if len(ids) != 1:
        raise ValueError(f"the tokenizer must close a text with one token, it adds {ids}")
    return ids[0]


def seed(buffers, tokens):
    """A valid single-text submission for the warmup and the capture of a graph."""
    for name in ("frame_index", "shared_prefix_length", "row_generations", "query_lengths", "token_ids", "positions"):
        buffers[name].zero_()
    for name in ("submission_sequence", "live_rows"):
        buffers[name].fill_(1)
    buffers["row_slot_ids"].fill_(-1)
    buffers["row_slot_ids"][0] = 0
    buffers["row_generations"][0] = 1
    buffers["query_lengths"][0] = tokens


def prepare(snapshot, config, *, progress=None, core_storage=None, model_id, served_model_name):
    del progress
    from transformers import AutoModel

    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)
    model = AutoModel.from_pretrained(snapshot, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    max_active, max_tokens = config.max_active, config.context
    encoder = Qwen3TextEncoder(model, max_tokens)
    buckets = encode_buckets(max_active, max_tokens)
    buffers = allocate_buffers(
        request_capacity(max_active), max_tokens, sorted({batch for batch, _ in buckets}), encoder.dimension, device)
    signatures = graph_signatures(buckets)
    forwards = {name: EncodeGraph(encoder, buffers, signature.batch_capacity, signature.token_capacity)
                for name, signature in signatures.items()}
    for tensor in (*buffers.values(), *(value for forward in forwards.values() for value in forward.buffers())):
        if not tensor.is_floating_point():
            record_numeric_tensor(tensor)
            if core_storage is not None:
                core_storage.numeric_storage.record(tensor)

    graphs = capture(forwards, signatures, buffers, device, core_storage, config.retain_graphs)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    session = PreparationSession()
    session.freeze()
    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=max_active,
        session=session,
        server_config=serving_config(
            snapshot, signatures, vocabulary=model.config.vocab_size, end_token=end_token_id(snapshot),
            max_tokens=max_tokens, max_active=max_active, model_id=model_id, served_model_name=served_model_name),
        memory_report=dict(
            rank=0, world_size=1, device=config.device, pages=0, page_tokens=0, page_bytes=0, kv_bytes=0,
            state_rows=0, state_row_bytes=0, graphs=len(graphs), free_device_bytes=free_bytes,
            total_device_bytes=total_bytes, headroom_bytes=config.headroom_bytes),
        forwards=forwards,
        export_zero_ranges=storage_ranges(list(buffers.values())),
        rebuild_weights=declare_weights(
            {"encoder": encoder}, components={"encoder.embed_tokens": "embedding", "encoder.norm": "norm"}),
        resources=(buffers, encoder, forwards, session),
    )


def capture(forwards, signatures, buffers, device, core_storage, retain_graphs):
    """Capture every graph into one scratch pool; Helios runs them one at a time."""
    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs = {}
    with torch.no_grad(), torch.cuda.device(device):
        for name in sorted(forwards, key=lambda name: -signatures[name].packed_token_capacity):
            seed(buffers, signatures[name].token_capacity)
            with torch.cuda.stream(stream):
                forwards[name]()
            stream.synchronize()
            graph = capture_graph(retain_graphs=retain_graphs)
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                forwards[name]()
            if core_storage is not None:
                recorded = getattr(graph, "_flare_graph_metadata", None) is not None or not retain_graphs
                graph = record_export_graph(
                    graph, core_storage, owners=(forwards[name],),
                    instantiation_flags=None if recorded else CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)
            elif retain_graphs:
                instantiate_graph(graph)
            graphs[name] = graph
        for tensor in buffers.values():
            tensor.zero_()
        torch.cuda.synchronize(device)
    return {name: graphs[name] for name in forwards}
