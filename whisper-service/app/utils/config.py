# ── 全域設定 ──
import os

# Whisper 模型大小
WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "large-v3")
