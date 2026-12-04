"""Generates tests/data/forward_reference.txt: what the PyTorch model computes
for a few Thai and English texts, for the C tests to compare with.

Usage (from the repository root):

    uv run --project tools --group reference tools/make_reference.py

The reference is transformers' AutoModel in float32 on the CPU, with eager
attention, at the model revision the exporter uses. The texts run as one
padded batch with an attention mask, truncated to 512 tokens, the way
embeddings are usually computed. For each text the file records the token
IDs, a sketch of the hidden states after the embeddings and after every
encoder block, and the mean-pooled, L2-normalized embedding. Why a sketch
and not every value: see docs/adr/0007-reference-outputs-for-the-forward-pass.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from export_model import DEFAULT_MODEL, DEFAULT_REVISION

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "tests" / "data" / "forward_reference.txt"

MAX_TOKENS = 512
# Dimensions of each token vector kept in the sketch, besides its L2 norm.
SKETCH_SIZE = 4
# Largest difference allowed between the padded batch and one text at a time.
BATCH_TOLERANCE = 1e-5


def long_text() -> str:
    """A passage that is longer than MAX_TOKENS tokens, to test truncation."""
    sentence = (
        "Embeddings turn text into vectors, so that similar sentences end up close together. "
        "เวกเตอร์ที่ใกล้กันหมายถึงประโยคที่มีความหมายใกล้กัน "
    )
    return "passage: " + sentence * 18


# (text, whether to record the hidden states of every layer). Every case
# records its embedding; layer sketches are kept for English, Thai, mixed and
# empty text only, so that the file stays small.
CASES: list[tuple[str, bool]] = [
    ("query: how much protein should a female eat", True),
    ("passage: The CDC recommends that women eat 46 grams of protein per day.", False),
    ("query: กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย", False),
    ("passage: ร้านกาแฟเปิดทุกวันตั้งแต่ 7 โมงเช้าถึง 6 โมงเย็น", True),
    ("query: วิธี deploy แอป React ขึ้น production", True),
    ("Hello world", False),
    ("", True),
    (long_text(), False),
]


@dataclass
class Case:
    text: str
    ids: list[int]
    layers: list[np.ndarray] | None  # hidden states, n_tokens x hidden_size each
    embedding: np.ndarray


def sketch_dims(hidden_size: int, count: int = SKETCH_SIZE) -> list[int]:
    """Evenly spaced dimensions, starting at 0."""
    return [i * hidden_size // count for i in range(count)]


def sketch(hidden: np.ndarray, dims: list[int]) -> np.ndarray:
    """For each token (row): its L2 norm, then its values at `dims`."""
    norms = np.linalg.norm(hidden.astype(np.float64), axis=1)
    return np.column_stack([norms, hidden[:, dims].astype(np.float64)])


def _numbers(values: np.ndarray) -> str:
    return " ".join(f"{float(v):.7g}" for v in np.ravel(values))


def format_reference(header: list[str], dims: list[int], cases: list[Case]) -> str:
    lines = [f"# {line}" for line in header]
    lines.append("dims " + " ".join(map(str, dims)))
    for case in cases:
        lines.append(f"case {case.text.encode().hex()}")
        lines.append("ids " + " ".join(map(str, case.ids)))
        for index, hidden in enumerate(case.layers or []):
            lines.append(f"layer {index} {_numbers(sketch(hidden, dims))}")
        lines.append(f"embedding {_numbers(case.embedding)}")
    return "\n".join(lines) + "\n"


def parse_reference(text: str) -> tuple[list[int], list[dict]]:
    """Reads a reference file back: the sketch dimensions and one dict per case."""
    dims: list[int] = []
    cases: list[dict] = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key, _, rest = line.partition(" ")
        if key == "dims":
            dims = [int(v) for v in rest.split()]
        elif key == "case":
            cases.append({"text": bytes.fromhex(rest).decode(), "layers": []})
        elif key == "ids":
            cases[-1]["ids"] = [int(v) for v in rest.split()]
        elif key == "layer":
            index, *values = rest.split()
            assert int(index) == len(cases[-1]["layers"])
            cases[-1]["layers"].append(np.array(values, dtype=np.float64))
        elif key == "embedding":
            cases[-1]["embedding"] = np.array(rest.split(), dtype=np.float64)
        else:
            raise ValueError(f"unknown line {key!r}")
    return dims, cases


def mean_pool(hidden, mask):
    """Mean of the token vectors where mask is 1, then L2 normalization (torch)."""
    import torch

    mask = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


def run_model() -> tuple[list[Case], list[str]]:
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL, revision=DEFAULT_REVISION)
    model = AutoModel.from_pretrained(
        DEFAULT_MODEL, revision=DEFAULT_REVISION, attn_implementation="eager"
    ).eval()
    if type(model).__name__ != "BertModel":
        raise SystemExit(f"expected a BertModel, got {type(model).__name__}")
    # The exporter writes position_offset 0: BertModel numbers positions from 0.
    if model.embeddings.position_ids[0, :4].tolist() != [0, 1, 2, 3]:
        raise SystemExit("position IDs do not start at 0")

    texts = [text for text, _ in CASES]
    encode = {"truncation": True, "max_length": MAX_TOKENS, "return_tensors": "pt"}
    batch = tokenizer(texts, padding=True, **encode)
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True)
        embeddings = mean_pool(out.last_hidden_state, batch["attention_mask"])

        cases = []
        for row, (text, with_layers) in enumerate(CASES):
            n = int(batch["attention_mask"][row].sum())
            # Padding must not change the result: compare with the text on its own.
            single = tokenizer(text, **encode)
            alone = mean_pool(model(**single).last_hidden_state, single["attention_mask"])
            diff = float((alone[0] - embeddings[row]).abs().max())
            if diff > BATCH_TOLERANCE:
                raise SystemExit(f"case {row}: batch and single embeddings differ by {diff}")
            layers = [h[row, :n].numpy() for h in out.hidden_states] if with_layers else None
            ids = batch["input_ids"][row, :n].tolist()
            cases.append(Case(text, ids, layers, embeddings[row].numpy()))

    header = [
        "Generated by tools/make_reference.py. Do not edit.",
        f"model {DEFAULT_MODEL} at {DEFAULT_REVISION}",
        f"transformers {transformers.__version__}, torch {torch.__version__}, float32 on the CPU,",
        "eager attention, all cases in one padded batch, truncated to 512 tokens.",
        "dims: the dimensions kept in each sketch. Then for each case:",
        "  case: the text as UTF-8 in hex; ids: its token IDs;",
        "  layer L: hidden state L (0 is the embeddings output), for each token its L2 norm",
        "    and its values at dims; embedding: the mean-pooled, L2-normalized embedding.",
    ]
    return cases, header


def main() -> None:
    cases, header = run_model()
    dims = sketch_dims(cases[0].embedding.shape[0])
    OUTPUT.write_text(format_reference(header, dims, cases), encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
