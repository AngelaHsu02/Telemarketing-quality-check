"""
GCS 工具模組
所有對 Google Cloud Storage 的讀寫都經過這裡
USE_GCS=false → 使用本機檔案系統
USE_GCS=true  → 使用 GCS bucket
"""
import os
import stat
import ssl
import json
import shutil
import urllib3
from pathlib import Path
from dotenv import load_dotenv

# 公司網路 SSL 攔截：全域關閉憑證驗證
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# import requests as _requests
# _orig_send = _requests.Session.send
# def _no_verify_send(self, r, **kw):
#     kw["verify"] = False
#     return _orig_send(self, r, **kw)
# _requests.Session.send = _no_verify_send

load_dotenv()

USE_GCS   = os.getenv("USE_GCS", "false").lower() == "true"
BUCKET    = os.getenv("GCS_BUCKET", "aiqa-data")

# BASE_DIR = 專案根目錄（gcs.py 在 app/utils/，往上兩層）
_THIS  = Path(__file__).resolve()
BASE_DIR = _THIS.parent.parent.parent

# ── GCS client（只在 USE_GCS=true 時初始化）──
_gcs_client  = None
_gcs_bucket  = None

def _get_bucket():
    global _gcs_client, _gcs_bucket
    if _gcs_bucket is None:
        from google.cloud import storage
        _gcs_client = storage.Client()
        _gcs_bucket = _gcs_client.bucket(BUCKET)
    return _gcs_bucket


# ════════════════════════════════════════════
#  公開 API
# ════════════════════════════════════════════

def local(rel_path: str) -> Path:
    """相對路徑 → 本機絕對路徑"""
    return BASE_DIR / rel_path


def exists(rel_path: str) -> bool:
    """檢查檔案是否存在"""
    if USE_GCS:
        return _get_bucket().blob(rel_path).exists()
    return local(rel_path).exists()


def read_bytes(rel_path: str) -> bytes:
    """讀取檔案為 bytes"""
    if USE_GCS:
        return _get_bucket().blob(rel_path).download_as_bytes()
    return local(rel_path).read_bytes()


def write_bytes(rel_path: str, data: bytes):
    """寫入 bytes 到檔案"""
    if USE_GCS:
        _get_bucket().blob(rel_path).upload_from_string(data)
    else:
        p = local(rel_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        p.write_bytes(data)


def read_text(rel_path: str, encoding="utf-8") -> str:
    """讀取文字檔"""
    if USE_GCS:
        return _get_bucket().blob(rel_path).download_as_text(encoding=encoding)
    return local(rel_path).read_text(encoding=encoding)


def write_text(rel_path: str, content: str, encoding="utf-8"):
    """寫入文字檔"""
    if USE_GCS:
        _get_bucket().blob(rel_path).upload_from_string(content, content_type="text/plain; charset=utf-8")
    else:
        p = local(rel_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        p.write_text(content, encoding=encoding)


def read_json(rel_path: str) -> dict:
    """讀取 JSON 檔"""
    return json.loads(read_text(rel_path))


def write_json(rel_path: str, data: dict):
    """寫入 JSON 檔"""
    write_text(rel_path, json.dumps(data, ensure_ascii=False, indent=2))


def upload_file(local_abs_path: str, rel_path: str):
    """把本機檔案上傳到 GCS（或複製到本機目標路徑）"""
    if USE_GCS:
        _get_bucket().blob(rel_path).upload_from_filename(local_abs_path)
    else:
        dst = local(rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_abs_path, dst)


def download_file(rel_path: str, local_abs_path: str):
    """從 GCS 下載到本機暫存路徑"""
    if USE_GCS:
        Path(local_abs_path).parent.mkdir(parents=True, exist_ok=True)
        _get_bucket().blob(rel_path).download_to_filename(local_abs_path)
    else:
        src = local(rel_path)
        Path(local_abs_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_abs_path)


def list_paths(prefix: str) -> list[str]:
    """列出 prefix 下所有檔案的相對路徑"""
    if USE_GCS:
        blobs = _get_bucket().list_blobs(prefix=prefix)
        return [b.name for b in blobs]
    else:
        base = local(prefix)
        if not base.exists():
            return []
        return [str(p.relative_to(BASE_DIR)).replace("\\", "/")
                for p in base.rglob("*") if p.is_file()]


def delete(rel_path: str):
    """刪除檔案"""
    if USE_GCS:
        blob = _get_bucket().blob(rel_path)
        if blob.exists():
            blob.delete()
    else:
        p = local(rel_path)
        if p.exists():
            p.unlink()


def makedirs(rel_path: str):
    """建立資料夾（GCS 不需要，本機才需要）"""
    if not USE_GCS:
        local(rel_path).mkdir(parents=True, exist_ok=True)


def path_join(folder: str, *parts: str) -> str:
    """
    路徑組合工具：
    GCS 模式 → 用 / 連接（GCS key 必須用 /）
    本機模式 → 用 os.path.join（Windows 用 \\）
    """
    if USE_GCS:
        return "/".join([folder.rstrip("/")] + list(parts))
    return os.path.join(folder, *parts)


class GCSPath:
    """
    輕量路徑物件，模擬 pathlib.Path 的 name / stem 屬性，
    供 GCS 模式下的檔案清單使用。
    """
    def __init__(self, rel_path: str):
        self._path = rel_path
        self.name  = rel_path.split("/")[-1]
        self.stem  = self.name.rsplit(".", 1)[0] if "." in self.name else self.name

    def __str__(self):
        return self._path

    def __repr__(self):
        return f"GCSPath('{self._path}')"


def read_meta(folder: str) -> dict:
    """讀取 meta.json（雲地通用）"""
    mp = path_join(folder, "meta.json")
    if USE_GCS:
        return read_json(mp) if exists(mp) else {}
    p = local(mp)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def write_meta(folder: str, meta: dict):
    """寫入 meta.json（雲地通用）"""
    mp = path_join(folder, "meta.json")
    if USE_GCS:
        write_json(mp, meta)
    else:
        p = local(mp)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def update_meta_field(folder: str, **kwargs):
    """更新 meta.json 的指定欄位（雲地通用）"""
    meta = read_meta(folder)
    meta.update(kwargs)
    write_meta(folder, meta)


def get_url(rel_path: str) -> str:
    """
    取得檔案的存取 URL
    本機模式 → http://localhost:8503/{rel_path}
    GCS 模式  → 產生有時效的 Signed URL（1 小時）
    Cloud Run / GCE：用 access_token + service_account_email 簽名（不需 key 檔）
    本機 + key 檔：直接用 service account 憑證簽名
    """
    if not USE_GCS:
        rel_url = rel_path.replace("\\", "/")
        return f"http://localhost:8503/{rel_url}"

    import datetime
    blob = _get_bucket().blob(rel_path)
    expiration = datetime.timedelta(hours=1)

    try:
        # Cloud Run / GCE：從 metadata server 取得 access_token 和 SA email
        import google.auth
        import google.auth.transport.requests
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        credentials.refresh(google.auth.transport.requests.Request())
        return blob.generate_signed_url(
            expiration=expiration,
            method="GET",
            version="v4",
            service_account_email=credentials.service_account_email,
            access_token=credentials.token,
        )
    except Exception:
        # fallback：本機 service account key 檔直接簽名
        return blob.generate_signed_url(
            expiration=expiration,
            method="GET",
            version="v4",
        )
