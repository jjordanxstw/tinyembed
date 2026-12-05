"""Tests for the .temb writer and reader."""

from __future__ import annotations

import struct
import subprocess
from dataclasses import replace

import numpy as np
import pytest

import export_model
import temb
from helpers import FIXTURE_CONFIG, binary, fixture_tensors


def u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def u64(data: bytes, offset: int) -> int:
    return struct.unpack_from("<Q", data, offset)[0]


@pytest.fixture
def fixture_file(tmp_path):
    path = tmp_path / "fixture.temb"
    temb.write_temb(path, FIXTURE_CONFIG, fixture_tensors())
    return path


def test_round_trip(fixture_file):
    config, tensors = temb.read_temb(fixture_file)
    assert replace(config, layer_norm_eps=1e-12) == FIXTURE_CONFIG
    assert config.layer_norm_eps == pytest.approx(1e-12)

    expected = fixture_tensors()
    assert [t.name for t in tensors] == [name for name, _ in expected]
    for info, (_, array) in zip(tensors, expected, strict=True):
        assert info.shape == array.shape
        assert info.offset % temb.ALIGNMENT == 0
        np.testing.assert_array_equal(temb.load_tensor(fixture_file, info), array)


def test_layout_follows_the_specification(fixture_file):
    data = fixture_file.read_bytes()
    tensors = fixture_tensors()

    # Header fields at the offsets in docs/weight-format.md.
    assert data[0:4] == b"TEMB"
    assert u32(data, 4) == 1
    assert u64(data, 8) == len(data)
    assert u64(data, 16) == temb.HEADER_SIZE
    assert u32(data, 24) == len(tensors)
    assert u32(data, 28) == temb.ARCH_BERT
    assert u32(data, 32) == FIXTURE_CONFIG.n_layers
    assert u32(data, 48) == FIXTURE_CONFIG.vocab_size
    assert struct.unpack_from("<f", data, 64)[0] == np.float32(1e-12)
    assert u32(data, 80) == FIXTURE_CONFIG.n_tokens
    assert u32(data, 96) == FIXTURE_CONFIG.unk_id
    assert u32(data, 100) == FIXTURE_CONFIG.tokenizer_flags
    assert data[104:128] == bytes(24)

    # The first tensor table entry, and its data.
    entry = data[128 : 128 + temb.ENTRY_SIZE]
    name, array = tensors[0]
    assert entry[:64] == name.encode().ljust(64, b"\0")
    offset = u64(entry, 64)
    assert offset == 4544  # first 64-byte boundary after the 128 + 42 * 104 = 4496 bytes
    assert u64(entry, 72) == array.nbytes
    assert u32(entry, 80) == temb.DType.F32
    assert u32(entry, 84) == 2
    assert struct.unpack_from("<4I", entry, 88) == (*array.shape, 1, 1)
    assert data[128 + len(tensors) * temb.ENTRY_SIZE : offset] == bytes(offset - 4496)
    assert data[offset : offset + array.nbytes] == array.astype("<f4").tobytes()


def test_matches_the_c_test_fixture(fixture_file, tmp_path):
    """The Python writer and the C test fixture builder agree byte for byte."""
    c_file = tmp_path / "c_fixture.temb"
    subprocess.run([binary("TINYEMBED_MAKE_FIXTURE"), str(c_file)], check=True)
    assert fixture_file.read_bytes() == c_file.read_bytes()


def test_int8_tensors_make_a_version_2_file(tmp_path):
    path = tmp_path / "q8.temb"
    tensors = export_model.quantize_tensors(fixture_tensors(), 4)
    temb.write_temb(path, FIXTURE_CONFIG, tensors)
    data = path.read_bytes()
    assert u32(data, 4) == 2
    _, infos = temb.read_temb(path)
    assert [t.name for t in infos] == [name for name, _ in tensors]
    assert {t.dtype for t in infos} >= {temb.DType.I8, temb.DType.F32}


def test_matches_the_quantized_c_test_fixture(tmp_path):
    """Quantization in the exporter and in the C fixture agree byte for byte."""
    python_file = tmp_path / "python-q8.temb"
    c_file = tmp_path / "c-q8.temb"
    tensors = export_model.quantize_tensors(fixture_tensors(), 4)
    temb.write_temb(python_file, FIXTURE_CONFIG, tensors)
    subprocess.run([binary("TINYEMBED_MAKE_FIXTURE"), "--quantize", "4", str(c_file)], check=True)
    assert python_file.read_bytes() == c_file.read_bytes()


def test_c_loader_accepts_python_output(fixture_file):
    result = subprocess.run(
        [binary("TINYEMBED_CLI"), "inspect", str(fixture_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "tensors:           42 " in result.stdout
    assert "tokenizer.types" in result.stdout


@pytest.mark.parametrize(
    ("tensors", "message"),
    [
        ([], "at least one tensor"),
        ([("bad name", np.zeros(1, np.float32))], "invalid tensor name"),
        ([("x" * 64, np.zeros(1, np.float32))], "invalid tensor name"),
        ([("", np.zeros(1, np.float32))], "invalid tensor name"),
        ([("a", np.zeros(1, np.float32)), ("a", np.zeros(1, np.float32))], "duplicate"),
        ([("a", np.zeros(0, np.float32))], "empty"),
        ([("a", np.zeros((1, 1, 1, 1, 1), np.float32))], "dimensions"),
        ([("a", np.array(1.0, np.float32))], "dimensions"),
        ([("a", np.zeros(1, np.float64))], "unsupported array dtype"),
    ],
)
def test_write_rejects_invalid_tensors(tmp_path, tensors, message):
    path = tmp_path / "bad.temb"
    with pytest.raises(temb.FormatError, match=message):
        temb.write_temb(path, FIXTURE_CONFIG, tensors)
    assert not path.exists()


def test_write_supports_every_dtype(tmp_path):
    arrays = {
        "f32": np.arange(3, dtype=np.float32),
        "f16": np.arange(3, dtype=np.float16),
        "i32": np.arange(-1, 2, dtype=np.int32),
        "i8": np.arange(-1, 2, dtype=np.int8),
        "u8": np.arange(3, dtype=np.uint8),
    }
    path = tmp_path / "dtypes.temb"
    temb.write_temb(path, FIXTURE_CONFIG, arrays.items())
    _, tensors = temb.read_temb(path)
    for info in tensors:
        assert info.dtype.name.lower() == info.name
        np.testing.assert_array_equal(temb.load_tensor(path, info), arrays[info.name])


def corrupt(path, offset: int, data: bytes) -> None:
    raw = bytearray(path.read_bytes())
    raw[offset : offset + len(data)] = data
    path.write_bytes(bytes(raw))


@pytest.mark.parametrize(
    ("offset", "data", "message"),
    [
        (0, b"TEMX", "bad magic"),
        (4, struct.pack("<I", 3), "unsupported version"),
        (8, struct.pack("<Q", 1), "header says"),
        (24, struct.pack("<I", 0), "tensor table"),
        (128 + 64, struct.pack("<Q", 4544 + 4), "invalid offset"),
        (128 + 104 + 64, struct.pack("<Q", 4544), "overlap"),
        (128 + 80, struct.pack("<I", 9), "invalid dtype"),
        (128 + 88, struct.pack("<I", 0), "invalid shape"),
        (128 + 72, struct.pack("<Q", 4), "size does not match"),
        (128, b"\xff", "invalid tensor name"),
    ],
)
def test_read_rejects_corrupted_files(fixture_file, offset, data, message):
    corrupt(fixture_file, offset, data)
    with pytest.raises(temb.FormatError, match=message):
        temb.read_temb(fixture_file)


def test_read_rejects_truncated_files(fixture_file):
    data = fixture_file.read_bytes()
    for size in (0, 3, 100, len(data) - 1):
        fixture_file.write_bytes(data[:size])
        with pytest.raises(temb.FormatError):
            temb.read_temb(fixture_file)
