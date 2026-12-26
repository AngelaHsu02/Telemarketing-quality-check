import base64
import os
import streamlit as st
import urllib.parse
from urllib.parse import quote
import socket

def local_path_to_download_button(path, display_name=None): #處理 str
    if not path:
        return "無檔案"

    from app.utils.gcs import USE_GCS, exists as gcs_exists, read_bytes as gcs_read_bytes

    # 檢查檔案是否存在（GCS 或本機）
    if USE_GCS:
        if not gcs_exists(path):
            return "無檔案"
    else:
        if not os.path.exists(path):
            return "無檔案"

    filename = str(path).replace("\\", "/").split("/")[-1]
    filetype = filename.split('.')[-1].lower()

    # 根據副檔名決定 MIME
    mime_map = {
        "txt": "text/plain",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "csv": "text/csv",
        "mp3": "audio/mpeg",
        "wav": "audio/wav"
    }
    mime_type = mime_map.get(filetype, "application/octet-stream")

    if USE_GCS:
        content = gcs_read_bytes(path)
    else:
        with open(path, "rb") as f:
            content = f.read()

    b64 = base64.b64encode(content).decode()
    href = f'data:{mime_type};base64,{b64}'

    label = display_name if display_name is not None else filename
    return f'<a href="{href}" download="{filename}">{label} ⬇️</a>'

def local_path_to_http_url(path) -> str:
    """
    檔案路徑 → 可存取的 HTTP URL：
    - USE_GCS=true  → GCS Signed URL（瀏覽器直接從 GCS 下載，Cloud Run / GCP 適用）
    - USE_GCS=false → http://{FILE_SERVER_HOST}:8503/...（serve.py，本機 / Container 適用）
    """
    from app.utils.gcs import USE_GCS

    rel_path = str(path).replace("\\", "/").lstrip("/")
    last_segment = rel_path.split("/")[-1]
    is_folder = "." not in last_segment  # 無副檔名 → 視為資料夾

    if USE_GCS and not is_folder:
        # GCS 檔案 → Signed URL（瀏覽器直接從 GCS 下載）
        from app.utils.gcs import get_url
        try:
            return get_url(rel_path)
        except Exception:
            return ""

    # 資料夾（目錄瀏覽）或本機模式 → 指向 serve.py（port 8503）
    # host 優先順序：
    # 1. FILE_SERVER_HOST 環境變數（手動覆蓋）
    # 2. Streamlit request header 自動取得（container / GCP VM 都適用，不用寫死 IP）
    # 3. fallback：自動偵測本機 IP
    host = os.getenv("FILE_SERVER_HOST", "").strip()
    if not host:
        try:
            request_host = st.context.headers.get("host", "")
            if request_host:
                host = request_host.split(":")[0]  # 去掉 port，只留 IP/domain
        except Exception:
            pass
    if not host:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            host = s.getsockname()[0]
            s.close()
        except Exception:
            host = "localhost"

    _this = os.path.dirname(os.path.abspath(__file__))
    BASE_DIR = os.path.dirname(os.path.dirname(_this))
    if USE_GCS:
        rel_path_for_url = rel_path
    else:
        rel_path_for_url = os.path.relpath(path, start=BASE_DIR).replace("\\", "/")
    return f"http://{host}:8503/{urllib.parse.quote(rel_path_for_url)}"

def local_path_to_http(path): #處理 str ## 包裝成 HTML <a>
    name = str(path).replace("\\", "/").split("/")[-1]
    return f'<a href="{local_path_to_http_url(path)}" target="_blank">{name}</a>'

# --- 新增：包裝器，能同時處理 str / list / None ---
def local_paths_to_download_button(val) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return local_path_to_download_button(val)
    if isinstance(val, (list, tuple, set)):
        items = [p for p in val if isinstance(p, str)]
        return "<br>".join(local_path_to_download_button(p) for p in items) if items else ""
    return ""

def local_paths_to_http(val) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return local_path_to_http(val)
    if isinstance(val, (list, tuple, set)):
        items = [p for p in val if isinstance(p, str)]
        return "<br>".join(local_path_to_http(p) for p in items) if items else ""
    return ""


