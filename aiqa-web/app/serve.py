"""
自訂 HTTP 檔案伺服器（port 8503）
本機模式：與 python -m http.server 相同，但對所有 text/* 回應強制加上 charset=utf-8，
          避免瀏覽器把繁體中文 UTF-8 檔案誤判為其他編碼而顯示亂碼。
GCS 模式：
  - 路徑為資料夾（無副檔名）→ 產生 HTML directory listing（列出 GCS prefix 下所有檔案）
  - 路徑為檔案 → 從 GCS 讀取並代理回傳
"""
import http.server
import socketserver
import os
import mimetypes
import urllib.parse
import html
import sys

import ssl
import urllib3
from dotenv import load_dotenv

# ── Windows CP950 終端機無法顯示 emoji，強制改為 UTF-8 輸出 ──
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# 專案根目錄（serve.py 在 app/，往上一層）
_SERVE_FILE = os.path.abspath(__file__)          # .../app/serve.py
_APP_DIR    = os.path.dirname(_SERVE_FILE)       # .../app/
_BASE_DIR   = os.path.dirname(_APP_DIR)          # 專案根目錄

load_dotenv(os.path.join(_BASE_DIR, ".env"))

# 公司透明 Proxy 攔截 HTTPS：全域關閉憑證驗證（與 gcs.py 保持一致）
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

USE_GCS    = os.getenv("USE_GCS", "false").lower() == "true"
GCS_BUCKET = os.getenv("GCS_BUCKET", "aiqa-data")

PORT = 8503

# GCS client（只在 USE_GCS=true 時初始化）
_bucket = None

def _get_bucket():
    global _bucket
    if _bucket is None:
        from google.cloud import storage
        _bucket = storage.Client().bucket(GCS_BUCKET)
    return _bucket


def _gcs_list_directory(prefix: str) -> bytes:
    """列出 GCS prefix 下所有檔案，產生 HTML directory listing。"""
    prefix = prefix.rstrip("/") + "/"
    bucket = _get_bucket()

    # 列出所有 blob（非遞迴：只取第一層的直接子項目）
    # 必須用同一個 iterator：.prefixes 只在跑完後才會被填入
    _iterator = bucket.list_blobs(prefix=prefix, delimiter="/")
    blobs = list(_iterator)
    sub_prefixes = list(_iterator.prefixes)

    display_prefix = "/" + prefix
    items_html = []

    # 上層連結
    parent = "/" + "/".join(prefix.rstrip("/").split("/")[:-1])
    items_html.append(f'<li><a href="{parent}/">..</a></li>')

    # 子資料夾
    for sp in sorted(sub_prefixes):
        rel = sp[len(prefix):]          # 去掉 prefix，只留子資料夾名稱
        name = html.escape(rel.rstrip("/") + "/")
        link = urllib.parse.quote("/" + sp.rstrip("/") + "/")
        items_html.append(f'<li><a href="{link}">{name}</a></li>')

    # 檔案
    for blob in sorted(blobs, key=lambda b: b.name):
        fname = blob.name[len(prefix):]  # 去掉 prefix，只留檔名
        if not fname:
            continue
        name = html.escape(fname)
        link = urllib.parse.quote("/" + blob.name)
        size = blob.size or 0
        items_html.append(f'<li><a href="{link}">{name}</a> ({size:,} bytes)</li>')

    body = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Directory listing for {html.escape(display_prefix)}</title></head>
<body>
<h1>Directory listing for {html.escape(display_prefix)}</h1>
<hr><ul>
{"".join(items_html)}
</ul><hr>
</body></html>"""
    return body.encode("utf-8")


class Utf8Handler(http.server.SimpleHTTPRequestHandler):
    def guess_type(self, path):
        ctype = super().guess_type(path)
        if isinstance(ctype, str) and ctype.startswith("text/") and "charset" not in ctype:
            return ctype + "; charset=utf-8"
        return ctype

    def do_GET(self):
        # ── 本機：資料夾或檔案都交給父類處理（原有行為）──
        local_path = self.translate_path(self.path)
        if os.path.isfile(local_path) or os.path.isdir(local_path):
            super().do_GET()
            return

        # ── GCS 模式 ──
        if not USE_GCS:
            self.send_error(404, "File not found")
            return

        gcs_path = urllib.parse.unquote(self.path.lstrip("/").rstrip("/"))

        # 判斷是資料夾（無副檔名）還是檔案（有副檔名）
        is_folder = "." not in gcs_path.split("/")[-1]

        if is_folder:
            # 產生 directory listing
            try:
                content = _gcs_list_directory(gcs_path)
            except Exception as e:
                self.send_error(500, f"GCS listing error: {e}")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            # 下載檔案
            try:
                content = _get_bucket().blob(gcs_path).download_as_bytes()
            except Exception as e:
                self.send_error(404, f"GCS not found: {e}")
                return
            mime, _ = mimetypes.guess_type(gcs_path)
            if not mime:
                mime = "application/octet-stream"
            if mime.startswith("text/") and "charset" not in mime:
                mime += "; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        if self.path == "/qa-feedback":
            import json as _j
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                data    = _j.loads(body)
                fb_file = data.get("file", "")
                key     = data.get("key", "")
                record  = data.get("record", {})
                if fb_file and key and record:
                    existing = {}
                    if os.path.exists(fb_file):
                        with open(fb_file, "r", encoding="utf-8") as f:
                            existing = _j.load(f)
                    # 去除 JS 內部用的 _key 欄位，不寫入 JSON
                    record.pop("_key", None)
                    existing[key] = record
                    with open(fb_file, "w", encoding="utf-8") as f:
                        _j.dump(existing, f, ensure_ascii=False, indent=2)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(('{"error":"' + str(e).replace('"', "'") + '"}').encode())
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        pass  # 不輸出每筆 request log，保持 terminal 乾淨


if __name__ == "__main__":
    # 從專案根目錄 serve（main.py 呼叫時 cwd 已設好）
    with socketserver.TCPServer(("", PORT), Utf8Handler) as httpd:
        print(f"✅ File server (UTF-8): http://0.0.0.0:{PORT}  (USE_GCS={USE_GCS})")
        httpd.serve_forever()
