# ── 全域設定（單一定義，所有模組 import 此處，勿在其他地方重複定義）──

# Whisper 模型大小（只改這一處即可全系統生效）
# 可選值："tiny" | "base" | "small" | "medium" | "large"
WHISPER_MODEL_SIZE: str = "large-v3"
