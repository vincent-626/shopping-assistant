"""Export the trained models to int8 ONNX, the format Vespa runs.

./scripts/train.sh
"""

import shutil
import sys

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from ..paths import ROOT

VESPA = ROOT / "vespa"
TARGETS = {
    "cross_encoder": (AutoModelForSequenceClassification, "logits", VESPA / "rerankers" / "minilm-esci"),
    "two_tower": (AutoModel, "last_hidden_state", ROOT / "data" / "models" / "arctic-xs-esci"),
}


def main(name: str):
    source = ROOT / "data" / name
    cls, output, target = TARGETS[name]
    target.mkdir(parents=True, exist_ok=True)
    options = {"add_pooling_layer": False} if cls is AutoModel else {}
    model = cls.from_pretrained(source, dtype=torch.float32, attn_implementation="eager", **options).eval()
    tok = AutoTokenizer.from_pretrained(source)
    enc = tok(["red shoes", "usb c cable 2m"], ["Red Shoe", "Cable"], padding=True, return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)[output]

    net = Net().eval()
    full = source / "model.onnx"
    axes = {n: {0: "batch", 1: "sequence"} for n in names}
    axes[output] = {0: "batch"} if output == "logits" else {0: "batch", 1: "sequence"}
    inputs = tuple(enc[n] for n in names)
    with torch.inference_mode():  # before the export, which can turn dropout back on
        want = net(*inputs).numpy()
    torch.onnx.export(
        net, inputs, full, input_names=names, output_names=[output], dynamic_axes=axes, opset_version=17, dynamo=False
    )
    quantize_dynamic(full, target / "model.onnx", weight_type=QuantType.QInt8)
    shutil.copy(source / "tokenizer.json", target / "tokenizer.json")
    feed = {n: enc[n].numpy() for n in names}
    for path in (full, target / "model.onnx"):
        got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feed)[0]
        size, off = path.stat().st_size / 1e6, np.abs(got - want).max()
        print(f"{path.relative_to(ROOT)}: {size:.0f} MB, max difference {off:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
