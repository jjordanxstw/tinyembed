"""Tests for the exporter, on tiny synthetic models (no download)."""

from __future__ import annotations

import itertools
import json
import subprocess

import numpy as np
import pytest

import charsmap
import export_model
import spm_model
import temb
from helpers import bert_shapes, binary, spm_model_bytes, write_safetensors

E5_CONFIG = {
    "architectures": ["BertModel"],
    "hidden_act": "gelu",
    "hidden_size": 384,
    "intermediate_size": 1536,
    "layer_norm_eps": 1e-12,
    "max_position_embeddings": 512,
    "model_type": "bert",
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "position_embedding_type": "absolute",
    "tokenizer_class": "XLMRobertaTokenizer",
    "type_vocab_size": 2,
    "vocab_size": 250037,
}
SPECIAL = {"bos": 0, "pad": 1, "eos": 2, "unk": 3}
CHARSMAP = charsmap.build({chr(0xFF41): "a"})  # FULLWIDTH A becomes a
SPM_PIECES = [("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3), ("▁a", -1.0, 1), ("b", -2.5, 1)]


def tiny_config(**overrides) -> dict:
    config = dict(
        E5_CONFIG,
        hidden_size=4,
        intermediate_size=8,
        max_position_embeddings=6,
        num_attention_heads=2,
        num_hidden_layers=1,
        vocab_size=9,
    )
    config.update(overrides)
    return config


def test_model_config_maps_e5():
    config = export_model.model_config(E5_CONFIG, 250002, SPECIAL, 7)
    assert config.arch == temb.ARCH_BERT
    assert (config.n_layers, config.hidden_size, config.n_heads) == (12, 384, 12)
    assert (config.intermediate_size, config.vocab_size, config.max_positions) == (
        1536,
        250037,
        512,
    )
    assert (config.type_vocab_size, config.position_offset, config.layer_norm_eps) == (2, 0, 1e-12)
    assert (config.n_tokens, config.bos_id, config.eos_id, config.pad_id, config.unk_id) == (
        250002,
        0,
        2,
        1,
        3,
    )
    assert config.tokenizer_flags == 7


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model_type": "xlm-roberta"}, "model_type"),
        ({"hidden_act": "relu"}, "hidden_act"),
        ({"position_embedding_type": "relative_key"}, "position_embedding_type"),
        ({"num_attention_heads": 5}, "multiple"),
        ({"vocab_size": 100}, "tokenizer has"),
    ],
)
def test_model_config_rejects_unsupported_models(overrides, message):
    with pytest.raises(export_model.ExportError, match=message):
        export_model.model_config(dict(E5_CONFIG, **overrides), 250002, SPECIAL, 7)


def test_xlmr_vocabulary_applies_the_fairseq_offset():
    model = spm_model.parse_model(spm_model_bytes(SPM_PIECES))
    vocab = export_model.xlmr_vocabulary(model)
    assert vocab.pieces == ["<s>", "<pad>", "</s>", "<unk>", "▁a", "b", "<mask>"]
    np.testing.assert_array_equal(
        vocab.scores, np.array([0, 0, 0, 0, -1, -2.5, 0], dtype=np.float32)
    )
    assert vocab.types.tolist() == [3, 3, 3, 2, 1, 1, 3]
    assert vocab.special == SPECIAL


def test_xlmr_vocabulary_rejects_other_models():
    bpe = spm_model.parse_model(spm_model_bytes(SPM_PIECES, model_type=spm_model.ModelType.BPE))
    with pytest.raises(export_model.ExportError, match="model type"):
        export_model.xlmr_vocabulary(bpe)
    swapped = spm_model.parse_model(
        spm_model_bytes([SPM_PIECES[1], SPM_PIECES[0], *SPM_PIECES[2:]])
    )
    with pytest.raises(export_model.ExportError, match="does not start"):
        export_model.xlmr_vocabulary(swapped)


def test_tokenizer_tensors():
    vocab = export_model.xlmr_vocabulary(spm_model.parse_model(spm_model_bytes(SPM_PIECES)))
    tensors = dict(export_model.tokenizer_tensors(vocab, CHARSMAP))
    assert list(tensors) == [
        "tokenizer.charsmap",
        "tokenizer.pieces",
        "tokenizer.piece_offsets",
        "tokenizer.scores",
        "tokenizer.types",
    ]
    pieces = tensors["tokenizer.pieces"].tobytes()
    offsets = tensors["tokenizer.piece_offsets"]
    assert offsets.dtype == np.dtype("<i4")
    assert [pieces[a:b].decode() for a, b in itertools.pairwise(offsets)] == vocab.pieces
    assert "tokenizer.charsmap" not in dict(export_model.tokenizer_tensors(vocab, b""))
    with pytest.raises(export_model.ExportError, match="normalization map"):
        export_model.tokenizer_tensors(vocab, b"\x00" * 8)


def test_tokenizer_flags():
    spec = spm_model.NormalizerSpec()
    assert export_model.tokenizer_flags(spec) == 7
    spec.add_dummy_prefix = False
    spec.escape_whitespaces = False
    assert export_model.tokenizer_flags(spec) == temb.TOKENIZER_REMOVE_EXTRA_WHITESPACES


def test_safetensors_reader(tmp_path):
    path = tmp_path / "w.safetensors"
    f32 = np.arange(6, dtype=np.float32).reshape(2, 3)
    f16 = np.array([1.5, -2.0], dtype=np.float16)
    bf16 = (np.array([3.0, -0.5], dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    write_safetensors(path, {"a": f32, "b": f16, "c": bf16})
    weights = export_model.Safetensors(path)
    np.testing.assert_array_equal(weights.float32("a"), f32)
    np.testing.assert_array_equal(weights.float32("b"), np.array([1.5, -2.0], np.float32))
    np.testing.assert_array_equal(weights.float32("c"), np.array([3.0, -0.5], np.float32))


def test_safetensors_reader_rejects_bad_offsets(tmp_path):
    path = tmp_path / "w.safetensors"
    write_safetensors(path, {"a": np.zeros(4, np.float32)})
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"[0, 16]", b"[0, 99]"))
    with pytest.raises(export_model.ExportError, match="out of bounds"):
        export_model.Safetensors(path)
    path.write_bytes(raw.replace(b"[0, 16]", b"[0, 12]") + b"")
    with pytest.raises(export_model.ExportError, match="does not match"):
        export_model.Safetensors(path).float32("a")
    path.write_bytes(b"\x01")
    with pytest.raises(export_model.ExportError, match="not a safetensors"):
        export_model.Safetensors(path)


def tiny_weights(config: temb.ModelConfig, prefix: str = "") -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    weights = {
        prefix + name: rng.standard_normal(shape).astype(np.float32)
        for name, shape in bert_shapes(config)
    }
    weights[prefix + "pooler.dense.weight"] = np.zeros(
        (config.hidden_size, config.hidden_size), np.float32
    )
    return weights


@pytest.mark.parametrize("prefix", ["", "bert."])
def test_bert_tensors_in_file_order(tmp_path, prefix):
    config = export_model.model_config(tiny_config(), 7, SPECIAL, 7)
    weights = tiny_weights(config, prefix)
    write_safetensors(tmp_path / "w.safetensors", weights)
    tensors = export_model.bert_tensors(
        export_model.Safetensors(tmp_path / "w.safetensors"), config
    )
    assert [name for name, _ in tensors] == [name for name, _ in bert_shapes(config)]
    for name, array in tensors:
        np.testing.assert_array_equal(array, weights[prefix + name])


def test_bert_tensors_rejects_missing_and_misshapen_weights(tmp_path):
    config = export_model.model_config(tiny_config(), 7, SPECIAL, 7)
    path = tmp_path / "w.safetensors"
    weights = tiny_weights(config)
    del weights["encoder.layer.0.output.dense.bias"]
    write_safetensors(path, weights)
    with pytest.raises(export_model.ExportError, match=r"output\.dense\.bias not found"):
        export_model.bert_tensors(export_model.Safetensors(path), config)

    weights = tiny_weights(config)
    weights["encoder.layer.0.intermediate.dense.weight"] = np.zeros((4, 8), np.float32)
    write_safetensors(path, weights)
    with pytest.raises(export_model.ExportError, match="has shape"):
        export_model.bert_tensors(export_model.Safetensors(path), config)

    write_safetensors(path, {"something.else": np.zeros(1, np.float32)})
    with pytest.raises(export_model.ExportError, match=r"word_embeddings\.weight not found"):
        export_model.bert_tensors(export_model.Safetensors(path), config)


@pytest.fixture
def tiny_model_files(tmp_path):
    """The files the exporter downloads, for a one-layer model with a seven-token vocabulary."""
    config_dict = tiny_config()
    config = export_model.model_config(config_dict, 7, SPECIAL, 7)
    (tmp_path / "config.json").write_text(json.dumps(config_dict))
    write_safetensors(tmp_path / "model.safetensors", tiny_weights(config))
    (tmp_path / "sentencepiece.bpe.model").write_bytes(
        spm_model_bytes(SPM_PIECES, charsmap=CHARSMAP)
    )
    vocab = [
        ["<s>", 0.0],
        ["<pad>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        ["▁a", -1.0],
        ["b", -2.5],
        ["<mask>", 0.0],
    ]
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "Unigram", "vocab": vocab}})
    )
    names = ("config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer.json")
    return {name: str(tmp_path / name) for name in names}


def test_export_writes_a_loadable_file(tiny_model_files, tmp_path):
    output = tmp_path / "out" / "tiny.temb"
    size = export_model.export(tiny_model_files, output)
    assert output.stat().st_size == size

    config, tensors = temb.read_temb(output)
    assert (config.n_layers, config.hidden_size, config.n_tokens, config.vocab_size) == (1, 4, 7, 9)
    assert config.tokenizer_flags == 7
    assert len(tensors) == 5 + 16 + 5


def test_c_loader_accepts_exported_file(tiny_model_files, tmp_path):
    output = tmp_path / "tiny.temb"
    export_model.export(tiny_model_files, output)
    result = subprocess.run(
        [binary("TINYEMBED_CLI"), "inspect", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "tokenizer:         sentencepiece unigram, 7 tokens" in result.stdout


def test_export_checks_tokenizer_json(tiny_model_files, tmp_path):
    with open(tiny_model_files["tokenizer.json"], encoding="utf-8") as f:
        data = json.load(f)
    data["model"]["vocab"][5] = ["c", -2.5]
    with open(tiny_model_files["tokenizer.json"], "w", encoding="utf-8") as f:
        json.dump(data, f)
    with pytest.raises(export_model.ExportError, match="vocabulary differs"):
        export_model.export(tiny_model_files, tmp_path / "x.temb")

    data["model"]["vocab"][5] = ["b", -2.6]
    with open(tiny_model_files["tokenizer.json"], "w", encoding="utf-8") as f:
        json.dump(data, f)
    with pytest.raises(export_model.ExportError, match="scores differ"):
        export_model.export(tiny_model_files, tmp_path / "x.temb")


def test_export_rejects_other_tokenizers(tiny_model_files, tmp_path):
    with open(tiny_model_files["config.json"], "w", encoding="utf-8") as f:
        json.dump(tiny_config(tokenizer_class="BertTokenizer"), f)
    with pytest.raises(export_model.ExportError, match="unsupported tokenizer"):
        export_model.export(tiny_model_files, tmp_path / "x.temb")


def test_main_reports_errors(monkeypatch, tiny_model_files, tmp_path, capsys):
    with open(tiny_model_files["config.json"], "w", encoding="utf-8") as f:
        json.dump(tiny_config(hidden_act="relu"), f)
    monkeypatch.setattr(export_model, "download", lambda *args: tiny_model_files)
    assert export_model.main(["--output", str(tmp_path / "x.temb")]) == 1
    assert "unsupported hidden_act" in capsys.readouterr().err
    assert not (tmp_path / "x.temb").exists()
