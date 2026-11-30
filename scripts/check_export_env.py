from pathlib import Path
from importlib import metadata
import sys


# ========== 配置区域 ==========

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 模型权重路径
MODEL_PATH = PROJECT_ROOT / "models/pt/yolo11m.pt"

# ONNX 输出目录
ONNX_DIR = PROJECT_ROOT / "models/onnx"

# 检查的 Python 包
PACKAGES = {
    "PyTorch": "torch",
    "Ultralytics": "ultralytics",
    "ONNX": "onnx",
    "ONNX Slim": "onnxslim",
}


# ========== 检查函数 ==========

def check_package(name: str, package: str) -> bool:
    try:
        version = metadata.version(package)
        print(f"[OK] {name}: {version}")
        return True
    except metadata.PackageNotFoundError:
        print(f"[Missing] {name}: Not installed")
        return False


def check_onnxruntime() -> bool:
    # GPU 版本和普通版本都可能提供 onnxruntime 模块
    for package in ("onnxruntime-gpu", "onnxruntime"):
        try:
            version = metadata.version(package)
            print(f"[OK] ONNX Runtime ({package}): {version}")
            return True
        except metadata.PackageNotFoundError:
            continue

    print("[Missing] ONNX Runtime")
    return False


def check_torch_cuda() -> None:
    try:
        import torch

        print(f"\nPyTorch CUDA version: {torch.version.cuda}")
        print(f"CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    except Exception as e:
        print(f"[Error] CUDA check failed: {e}")


def check_paths() -> None:
    print("\n========== File Check ==========")

    if MODEL_PATH.is_file():
        print(f"[OK] Model: {MODEL_PATH}")
        print(f"     Size: {MODEL_PATH.stat().st_size / 1024**2:.2f} MB")
    else:
        print(f"[Missing] Model: {MODEL_PATH}")

    if ONNX_DIR.is_dir():
        print(f"[OK] ONNX output directory: {ONNX_DIR}")
    else:
        print(f"[Missing] ONNX output directory: {ONNX_DIR}")


# ========== 主程序 ==========

def main():
    print("========== Python Environment ==========")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Interpreter: {sys.executable}")

    print("\n========== Package Check ==========")

    results = {}

    for name, package in PACKAGES.items():
        results[name] = check_package(name, package)

    results["ONNX Runtime"] = check_onnxruntime()

    print("\n========== CUDA Check ==========")
    check_torch_cuda()

    check_paths()

    print("\n========== Summary ==========")

    required = ("PyTorch", "Ultralytics", "ONNX")

    if all(results[name] for name in required):
        print("[OK] Basic ONNX export dependencies are ready.")
    else:
        print("[Warning] Some required dependencies are missing.")

    if not results["ONNX Slim"]:
        print("[Info] ONNX Slim is optional; export can disable simplification.")

    if not results["ONNX Runtime"]:
        print("[Info] ONNX Runtime is optional; it is useful for model validation.")


if __name__ == "__main__":
    main()
