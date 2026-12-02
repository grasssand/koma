"""修正官方 QR 超分导出模型的固定 Crop 终点，保持所有学习权重不变。

使用：uv run --no-sync --with onnx==1.23.2 python scripts/fix_wechat_qr_sr.py INPUT OUTPUT
输入必须是资源清单所记录的原始上游模型；onnx 只用于离线修正，不是运行时依赖。
"""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import onnx

SOURCE_SHA256 = "125ab273d59717c5bf4c5dfb674aa9630d3df42e05b99d2d6fa5ffea32fe34f6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        parser.error("输入不是清单记录的原始 QR 超分模型，拒绝修改")
    model = onnx.load_from_string(source)
    ends = next(item for item in model.graph.initializer if item.name == "Crop1_ends22")
    # 原 Caffe Crop 参照 upsample/rec 的实际形状：反卷积分支为 2H-1 × 2W-1，
    # nearest 分支为 2H × 2W。固定 447 只适用于 224 输入；-1 随实际输入去末行末列。
    ends.int64_data[:] = [-1, -1]
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=args.output.parent,
            prefix=args.output.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(model.SerializeToString())
        os.replace(temporary, args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
