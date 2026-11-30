
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
import torch
import onnxruntime as ort
from ultralytics import YOLO


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Model
MODEL_PATH = PROJECT_ROOT / "models/pt/yolo11m.pt"

# Output
OUTPUT_DIR = PROJECT_ROOT / "models/onnx"
OUTPUT_PATH = OUTPUT_DIR / f"{MODEL_PATH.stem}.onnx"

# Export parameters
IMAGE_SIZE = 640
BATCH_SIZE = 1
OPSET = None             # Use Ultralytics default
DEVICE = "auto"          # auto / cpu / 0
DYNAMIC = False
SIMPLIFY = False
HALF = False             # FP32 -
NMS = False

# Whether to overwrite an existing ONNX file
OVERWRITE = False

# Run an ONNX Runtime smoke test after exporting
RUN_ORT_TEST = True


# ============================================================
# Helper functions
# ============================================================

def get_device():
    if DEVICE == "auto":
        return 0 if torch.cuda.is_available() else "cpu"

    return DEVICE


def format_shape(value_info):
    dims = value_info.type.tensor_type.shape.dim

    result = []

    for dim in dims:
        if dim.HasField("dim_value"):
            result.append(dim.dim_value)
        elif dim.dim_param:
            result.append(dim.dim_param)
        else:
            result.append("?")

    return result


def validate_onnx(model_path: Path):
    print("\n========== ONNX Validation ==========")

    model = onnx.load(str(model_path))

    # Check graph structure
    onnx.checker.check_model(model)

    print("[OK] ONNX graph validation passed.")
    print(f"IR version: {model.ir_version}")

    for opset in model.opset_import:
        print(f"Opset version: {opset.version}")

    print("\nInputs:")

    for item in model.graph.input:
        print(f"  {item.name}: {format_shape(item)}")

    print("\nOutputs:")

    for item in model.graph.output:
        print(f"  {item.name}: {format_shape(item)}")

    return model


def test_onnx_runtime(model_path: Path):
    print("\n========== ONNX Runtime Test ==========")

    try:
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"]
        )

        input_info = session.get_inputs()[0]

        # Generate a dummy input
        dummy_input = np.zeros(
            (BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.float32
        )

        # Execute inference
        outputs = session.run(
            None,
            {input_info.name: dummy_input}
        )

        print("[OK] ONNX Runtime inference passed.")

        for i, output in enumerate(outputs):
            print(f"Output {i}: {output.shape}, {output.dtype}")

    except Exception as e:
        print(f"[Warning] ONNX Runtime test failed: {e}")
        print("The ONNX file is still available for further inspection.")


# ============================================================
# Main
# ============================================================

def main():
    print("========== YOLO ONNX Export ==========")

    # 1. Check paths
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists() and not OVERWRITE:
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PATH}\n"
            "Set OVERWRITE = True if you want to replace it."
        )

    # 2. Check device
    device = get_device()

    if device == 0 and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print(f"Model: {MODEL_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Device: {device}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")

    # 3. Export in a temporary directory
    # Ultralytics 8.3.163 saves ONNX next to the source .pt.
    # Use a temporary copy to keep models/pt clean.

    with tempfile.TemporaryDirectory(
        prefix=".onnx_export_",
        dir=OUTPUT_DIR
    ) as temp_dir:

        temp_model_path = Path(temp_dir) / MODEL_PATH.name

        shutil.copy2(MODEL_PATH, temp_model_path)

        model = YOLO(str(temp_model_path))

        print("\n========== Exporting ==========")

        exported = model.export(
            format="onnx",
            imgsz=IMAGE_SIZE,
            batch=BATCH_SIZE,
            device=device,
            dynamic=DYNAMIC,
            simplify=SIMPLIFY,
            half=HALF,
            opset=OPSET,
            nms=NMS,
        )

        exported_path = Path(exported)

        if not exported_path.is_file():
            raise FileNotFoundError(
                f"Exported ONNX not found: {exported_path}"
            )

        print(f"\n[OK] Exported: {exported_path}")

        # 4. Validate ONNX
        validate_onnx(exported_path)

        # 5. Optional inference test
        if RUN_ORT_TEST:
            test_onnx_runtime(exported_path)

        # 6. Move to the final destination
        exported_path.replace(OUTPUT_PATH)

    print("\n========== Export Complete ==========")
    print(f"Model saved to: {OUTPUT_PATH}")
    print(f"Size: {OUTPUT_PATH.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
