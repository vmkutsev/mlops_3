from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_MODEL_DIR = ROOT_DIR / "rubert-mini-frida"
ONNX_MODEL_PATH = ROOT_DIR / "models" / "rubert-mini-frida.onnx"

MAX_LENGTH = 512
HOST = "127.0.0.1"
BASELINE_PORT = 8000
ONNX_PORT = 8001
DYNAMIC_PORT = 8002
