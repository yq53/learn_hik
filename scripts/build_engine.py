from pathlib import Path
import shutil
import subprocess
import shlex


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Input model
ONNX_PATH = PROJECT_ROOT / "models/onnx/yolo11m.onnx"

# Output model
ENGINE_DIR = PROJECT_ROOT / "models/engine"
ENGINE_PATH = ENGINE_DIR / "yolo11m.engine"

# Build log
LOG_DIR = PROJECT_ROOT / "logs"
LOG_PATH = LOG_DIR / "yolo11m_build.log"

# TensorRT executable
TRTEXEC_NAME = "trtexec"

# Precision configuration
# TensorRT 11 uses strongly typed networks.
# Disable TF32 tactics for a strict FP32 baseline.
DISABLE_TF32 = True

# Whether to skip inference after building
# False: build + inference benchmark
# True: build only
SKIP_INFERENCE = False

# Whether to overwrite an existing engine
OVERWRITE = False


# ============================================================
# Build
# ============================================================

def main():

    print("========== TensorRT Engine Builder ==========")

    # 1. Check ONNX
    if not ONNX_PATH.is_file():
        raise FileNotFoundError(
            f"ONNX model not found: {ONNX_PATH}"
        )

    print(f"ONNX: {ONNX_PATH}")
    print(f"Size: {ONNX_PATH.stat().st_size / 1024**2:.2f} MB")

    # 2. Locate trtexec
    trtexec = shutil.which(TRTEXEC_NAME)

    if trtexec is None:
        raise FileNotFoundError(
            f"Cannot find {TRTEXEC_NAME}. "
            "Please check your TensorRT installation."
        )

    print(f"TensorRT executable: {trtexec}")

    # 3. Prepare output directories
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if ENGINE_PATH.exists() and not OVERWRITE:
        raise FileExistsError(
            f"Engine already exists: {ENGINE_PATH}\n"
            "Set OVERWRITE = True to replace it."
        )

    # Use a temporary file to avoid leaving a partial engine
    # at the final destination if building fails.
    temp_engine = ENGINE_DIR / (
        f".{ENGINE_PATH.stem}.building{ENGINE_PATH.suffix}"
    )

    if temp_engine.exists():
        temp_engine.unlink()

    # 4. Construct command
    command = [
        trtexec,
        f"--onnx={ONNX_PATH}",
        f"--saveEngine={temp_engine}",
    ]

    if DISABLE_TF32:
        command.append("--noTF32")

    if SKIP_INFERENCE:
        command.append("--skipInference")

    print("\n========== Build Configuration ==========")
    print(f"Precision: FP32")
    print(f"TF32 tactics disabled: {DISABLE_TF32}")
    print(f"Skip inference: {SKIP_INFERENCE}")
    print(f"Overwrite: {OVERWRITE}")

    print("\n========== Executing TensorRT ==========")
    print(shlex.join(command))
    print(f"\nLog: {LOG_PATH}\n")

    # 5. Execute trtexec and save logs
    try:
        with LOG_PATH.open("w", encoding="utf-8") as log:

            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            if process.stdout is None:
                raise RuntimeError("Cannot capture trtexec output.")

            for line in process.stdout:
                print(line, end="")
                log.write(line)
                log.flush()

            return_code = process.wait()

    except OSError as e:
        if temp_engine.exists():
            temp_engine.unlink()
        raise RuntimeError(f"Failed to execute trtexec: {e}") from e

    # 6. Check result
    if return_code != 0:
        if temp_engine.exists():
            temp_engine.unlink()

        raise RuntimeError(
            f"TensorRT build failed. Return code: {return_code}\n"
            f"Check log: {LOG_PATH}"
        )

    if not temp_engine.is_file() or temp_engine.stat().st_size == 0:
        raise RuntimeError(
            "TensorRT returned success, but no valid engine was produced."
        )

    # 7. Move temporary engine to final destination
    temp_engine.replace(ENGINE_PATH)

    print("\n========== Build Complete ==========")
    print(f"Engine: {ENGINE_PATH}")
    print(f"Size: {ENGINE_PATH.stat().st_size / 1024**2:.2f} MB")
    print(f"Log: {LOG_PATH}")


if __name__ == "__main__":
    main()
