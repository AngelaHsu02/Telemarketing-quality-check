import os
import stat
from datetime import datetime
from app.utils.gcs import USE_GCS, makedirs, read_text, write_text, write_bytes, exists
from pathlib import Path

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR  = os.path.dirname(_THIS_DIR)
BASE_DIR  = os.path.dirname(_APP_DIR)


def init_project_log_folder(acceptance_id: str) -> str:
    """
    建立受理編號專案資料夾。
    GCS 模式：GCS 不需要 mkdir，直接回傳路徑字串。
    本機模式：建立實際資料夾。
    """
    rel = f"data/{acceptance_id}"
    if USE_GCS:
        print(rel)
        return rel
    else:
        folder = os.path.join(BASE_DIR, "data", acceptance_id)
        os.makedirs(folder, exist_ok=True)
        print(folder)
        return folder


def append_log(acceptance_id: str, message: str):
    """操作日誌附加一行"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}\n"

    if USE_GCS:
        rel = f"data/{acceptance_id}/操作紀錄.log"
        existing = read_text(rel) if exists(rel) else ""
        write_text(rel, existing + line)
    else:
        folder = os.path.join(BASE_DIR, "data", acceptance_id)
        os.makedirs(folder, exist_ok=True)
        log_path = os.path.join(folder, "操作紀錄.log")
        if os.path.exists(log_path):
            os.chmod(log_path, stat.S_IWRITE)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line)
        os.chmod(log_path, stat.S_IREAD)


def write_and_protect(file_path: str, content_bytes: bytes):
    """
    寫入 bytes 並設定唯讀保護。
    GCS 模式：直接寫入，沒有 chmod 概念。
    本機模式：寫入後設唯讀。
    """
    if USE_GCS:
        # file_path 在 GCS 模式下是相對路徑（rel_path）
        write_bytes(file_path, content_bytes)
    else:
        if os.path.exists(file_path):
            os.chmod(file_path, stat.S_IWRITE)
        with open(file_path, "wb") as f:
            f.write(content_bytes)
        os.chmod(file_path, stat.S_IREAD)


def protect_file(file_path: str):
    """設定唯讀保護（GCS 模式不需要）"""
    if USE_GCS:
        return
    if not os.path.exists(file_path):
        return
    os.chmod(file_path, stat.S_IREAD)
