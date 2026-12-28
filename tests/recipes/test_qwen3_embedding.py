# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of the Qwen3-Embedding graph body against Transformers and of its serving metadata."""

import json

from google.protobuf import json_format
import pytest
import torch

transformers = pytest.importorskip("transformers")

from ignition.preparation import runtime_core_pb2 as pb  # noqa: E402
from ignition.preparation.rebuild_manifest import declare_weights, declared_views  # noqa: E402

from hyperflare_recipes.recipes import recipes  # noqa: E402
from hyperflare_recipes.recipes.qwen3_embedding import bootstrap  # noqa: E402
from hyperflare_recipes.recipes.qwen3_embedding.model import Qwen3TextEncoder, unpack_texts  # noqa: E402
from hyperflare_recipes.recipes.qwen3_embedding.recipe import RECIPE, encode_buckets  # noqa: E402

VOCABULARY = 97


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=VOCABULARY, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=256, rope_theta=1_000_000)
    config._attn_implementation = "sdpa"
    return transformers.Qwen3Model(config).eval()


def texts(*lengths):
    generator = torch.Generator().manual_seed(7)
    return [torch.randint(1, VOCABULARY, (length,), generator=generator) for length in lengths]


def reference(model, text):
    hidden = model(input_ids=text.unsqueeze(0), use_cache=False).last_hidden_state[0, -1]
    return hidden / hidden.norm()


def submit(buffers, items, *, slots=None):
    slots = list(range(len(items))) if slots is None else slots
    packed = torch.cat(items)
    buffers["token_ids"].fill_(VOCABULARY - 1)
    buffers["token_ids"][:len(packed)] = packed.int()
    buffers["query_lengths"].fill_(31)
    buffers["row_slot_ids"].fill_(-1)
    for row, (slot, item) in enumerate(zip(slots, items)):
        buffers["query_lengths"][row] = len(item)
        buffers["row_slot_ids"][row] = slot
        buffers["row_generations"][row] = 100 + row
    buffers["live_rows"].fill_(len(items))
    buffers["submission_sequence"].fill_(5)


def test_texts_are_unpacked_into_right_padded_rows():
    rows = unpack_texts(torch.tensor([1, 2, 3, 4, 5, 9, 9, 9]), torch.tensor([2, 3]), 4)
    assert rows.tolist() == [[1, 2, 0, 0], [3, 4, 5, 0]]


@torch.no_grad()
def test_a_packed_batch_embeds_every_text_as_transformers_does_alone(model):
    items = texts(5, 32, 1, 17)
    lengths = torch.tensor([len(item) for item in items])
    packed = torch.cat((*items, torch.full((128 - int(lengths.sum()),), VOCABULARY - 1)))
    embedded = Qwen3TextEncoder(model, 64)(packed, lengths, 32)
    assert embedded.dtype == torch.float32
    for row, item in zip(embedded, items):
        torch.testing.assert_close(row, reference(model, item), atol=2e-6, rtol=2e-5)


@torch.no_grad()
def test_a_graph_answers_its_active_rows_and_completes_their_slots(model):
    buffers = bootstrap.allocate_buffers(8, 256, (4,), 64, torch.device("cpu"))
    graph = bootstrap.EncodeGraph(Qwen3TextEncoder(model, 64), buffers, 4, 32)
    items = texts(9, 32)
    submit(buffers, items, slots=[3, 0])
    buffers["frame_index"].fill_(1)
    graph()
    output = buffers["embedding_b4"]
    for row, item in zip(output, items):
        torch.testing.assert_close(row, reference(model, item), atol=2e-6, rtol=2e-5)
    assert not output[2:].any()
    records = buffers["completion_records"]
    assert not records[0].any()
    assert records[1, 3].tolist() == [100, 5, 9, 0, -1, 2, 0, 0, 0, 0, 0, 0, -1, 0, 0, 1, -1]
    assert records[1, 0, :3].tolist() == [101, 5, 32]
    assert not records[1, [1, 2, 4, 5, 6, 7]].any()


def test_every_bucket_fits_one_text_of_the_longest_length():
    buckets = encode_buckets(16)
    assert len(set(buckets)) == len(buckets)
    assert max(batch * tokens for batch, tokens in buckets) == RECIPE.context == max(tokens for _, tokens in buckets)
    assert {tokens for batch, tokens in buckets if batch == 1} == {64, 128, 256, 512, 1024, 2048, 4096, 8192}
    assert (16, 512) in buckets and (8, 1024) in buckets
    assert max(batch for batch, _ in encode_buckets(4)) == 4


def test_serving_metadata_is_a_stateless_embedding_contract(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<|endoftext|>": 0, "a": 1}, unk_token="a"))
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="$A <|endoftext|>", special_tokens=[("<|endoftext|>", 0)])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer"}))
    assert bootstrap.end_token_id(tmp_path) == 0
    signatures = bootstrap.graph_signatures(encode_buckets(16))
    config = bootstrap.serving_config(
        tmp_path, signatures, vocabulary=VOCABULARY, end_token=0, max_tokens=8192, max_active=16,
        model_id="Qwen/Qwen3-Embedding-4B", served_model_name="Qwen3-Embedding-4B")
    assert config["pages"] == config["state_rows"] == config["page_tokens"] == 0
    parsed = json_format.ParseDict(config["model_contract"], pb.ModelContract())
    assert list(parsed.frontend.encode.single_suffix_tokens) == [0]
    for graph, signature in zip(parsed.graphs, signatures.values()):
        assert graph.kind == pb.ENCODE
        assert [(output.buffer, output.kind) for output in graph.outputs] == [
            (f"embedding_b{signature.batch_capacity}", pb.EMBEDDING_F32)]
        assert {value.buffer for value in graph.inputs} == set(bootstrap.INPUTS)
    assert sum(output.default_variant for graph in parsed.graphs for output in graph.outputs) == 1


def test_every_weight_is_declared(model):
    encoder = Qwen3TextEncoder(model, 64)
    declared = {view[2].data_ptr() for view in declared_views(declare_weights(
        {"encoder": encoder}, components={"encoder.embed_tokens": "embedding", "encoder.norm": "norm"}))}
    assert declared >= {weight.data_ptr() for weight in encoder.parameters()}


def test_the_recipe_is_registered():
    assert RECIPE in recipes()
