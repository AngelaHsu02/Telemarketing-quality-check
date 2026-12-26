
import logging
import os as _os
import sys
import builtins


# ── Logging 設定：所有 print 同步寫入 log 檔 ──
# web.py is at app/ui/web.py
# go up 3 levels to reach project root: ui -> app -> project root
CODE_DIR = _os.path.dirname(_os.path.abspath(__file__))
_APP_DIR = _os.path.dirname(CODE_DIR)
BASE_DIR = _os.path.dirname(_APP_DIR)

# 確保專案根目錄在 sys.path，讓 `from app.xxx import` 可以找到
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# ── 將 vendor/ffmpeg-master-latest-win64-gpl/bin 加入到系統 PATH，使 pydub 能正常執行 ffmpeg/ffprobe ──
_ffmpeg_bin = _os.path.join(BASE_DIR, "vendor", "ffmpeg-master-latest-win64-gpl", "bin")
if _os.path.exists(_ffmpeg_bin):
    _os.environ["PATH"] = _ffmpeg_bin + _os.pathsep + _os.environ.get("PATH", "")

_log_dir = _os.path.join(BASE_DIR, "logs")
_os.makedirs(_log_dir, exist_ok=True)

import datetime as _dt
from zoneinfo import ZoneInfo as _ZoneInfo
_TW_TZ = _ZoneInfo("Asia/Taipei")

class _TaiwanFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        dt = _dt.datetime.fromtimestamp(record.created, tz=_TW_TZ)
        return dt.strftime(datefmt or "%Y-%m-%d %H:%M:%S%z")

_TERMINAL_LOG = _os.path.join(_log_dir, "terminal.log")

# ── 防止 Streamlit 重渲染時重複加 handler（每次重跑 web.py 都會到這裡）──
_root_logger = logging.getLogger()
_already_added = any(
    isinstance(h, logging.FileHandler)
    and _os.path.abspath(getattr(h, "baseFilename", "")) == _os.path.abspath(_TERMINAL_LOG)
    for h in _root_logger.handlers
)
if not _already_added:
    _terminal_handler = logging.FileHandler(_TERMINAL_LOG, encoding="utf-8", mode="a")
    _terminal_handler.setFormatter(_TaiwanFormatter("%(asctime)s [%(levelname)s] %(message)s"))
    _root_logger.setLevel(logging.DEBUG)
    _root_logger.addHandler(_terminal_handler)

# ── 防止 app_logger 的訊息透過 propagate 再寫一次到 root（避免雙重記錄）──
logging.getLogger("app").propagate = False

if not hasattr(builtins, "_original_print"):
    import functools
    setattr(builtins, "_original_print", getattr(builtins, "print"))
    
    @functools.wraps(getattr(builtins, "_original_print"))
    def custom_print(*args, **kwargs):
        getattr(builtins, "_original_print")(*args, **kwargs)
        logging.info(" ".join(str(a) for a in args))
    setattr(builtins, "print", custom_print)
# ─────────────────────────────────────────────

# ── 結構化 User Logger：記錄 user@IP，便於多人問題追蹤 ──
from app.utils.app_logger import get_user_logger

def _get_client_ip() -> str:
    """取得目前 Streamlit session 的 client IP（找不到則回傳 unknown）"""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
        if ctx is None:
            return "unknown"
        from streamlit.runtime import get_instance
        client = get_instance().get_client(ctx.session_id)
        if client and hasattr(client, "request"):
            ip = (
                client.request.headers.get("X-Forwarded-For")
                or client.request.headers.get("X-Real-Ip")
                or getattr(client.request, "remote_ip", None)
                or "unknown"
            )
            return ip.split(",")[0].strip()
    except Exception:
        pass
    return "unknown"

def get_log():
    """
    取得帶有 [employee_id@client_IP] 前綴的 logger。
    在任何需要記錄使用者操作的地方呼叫：
        log = get_log()
        log.info("上傳音檔完成")
        log.warning("音檔為空")
        log.error("轉文字失敗", exc_info=True)   # ← 自動帶 traceback
    """
    import streamlit as _st
    user_id = _st.session_state.get("employee_id", "unknown")
    ip      = _get_client_ip()
    return get_user_logger(user_id, ip)
# ──────────────────────────────────────────────────────────────────────────────


import streamlit as st
import pandas as pd
import numpy as np
import time
import os, shutil
from app.qa.callcompliance import exceltodict, run_callcompliance
import io
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
_TW_TZ = ZoneInfo("Asia/Taipei")
def _now_tw(): return datetime.now(_TW_TZ)
import subprocess 
from app.utils.log import init_project_log_folder, append_log, write_and_protect, protect_file
from app.utils.gcs import USE_GCS, path_join, read_json, write_json, exists as gcs_exists, read_bytes as gcs_read_bytes, write_bytes as gcs_write_bytes, list_paths as gcs_list_paths, delete as gcs_delete, read_meta as _read_meta, write_meta as _write_meta, update_meta_field as _update_meta_field
from app.utils.open_localfile import local_path_to_download_button, local_path_to_http, local_path_to_http_url
import streamlit as st
import base64
import sys
import json
import app.qa.qa_agent as qa_agent
from app.qa.qa_agent import fmt_evidence, get_checkpoints, get_qa_result
from app.qa.load_question_sets import build_dynamic_qset
from dotenv import load_dotenv
import os
from app.utils.load_history import load_history_from_logs
from app.utils.reset import reset_project
from app.utils.dedup_audio import dedup_by_name, _norm_path, _norm_paths
from app.utils.reupload_audio import _make_writable, _safe_remove, clean_project_media
from app.utils.media_reconcile import reconcile_project_media_state, reconcile_project_transcript_state
from app.utils.utils import update_meta, parse_reuse_keywords_to_fileobjs, write_meta_and_header, unit_code_from_acceptance #,infer_unit_code_from_context
import io
from io import BytesIO
from app.audio.audio_duration import _read_bytes_preserve, get_audio_duration_seconds, format_duration, get_size_mb_from_bytes


st.set_page_config(layout="wide")

# ── 聲道對應表（集中管理）──
# unit_code: "1"=服中, "2"=智客, "3"=直效（無聲道）
CHANNEL_MAP = {
    "1": {"客服": "_left",  "客戶": "_right"},  # 服中：客服在左聲道
    "2": {"客服": "_right", "客戶": "_left"},   # 智客：客服在右聲道
    # 直效("3")：無聲道分割，不做聲道聯動
}

# ✅ 指定 .env 路徑
load_dotenv()
# ✅ 正確取得變數：只填變數名稱，不要填入完整路徑
VALID_USERNAME = os.getenv("VALID_USERNAME")
VALID_PASSWORD = os.getenv("VALID_PASSWORD")
print("✅ 登入帳密已設定：", bool(VALID_USERNAME and VALID_PASSWORD))

# ✅ Session flag: 是否登入成功
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

# ✅ 尚未登入時，顯示輸入框
if not st.session_state.authenticated:
    st.title("請登入音檔檢核系統")

    with st.form("login_form", clear_on_submit=True):
        username = st.text_input("使用者名稱")
        password = st.text_input("密碼", type="password")
        submitted = st.form_submit_button("登入")

        if submitted:
            if username == VALID_USERNAME and password == VALID_PASSWORD:
                st.success("✅ 登入成功，正在進入系統...")
                st.session_state.authenticated = True
                st.session_state.go_home = True  # ✅ 這會讓導航預設選「開新專案」
                time.sleep(1)
                st.rerun()  # 重新載入頁面進入主流程
            else:
                st.error("⛔ 帳號或密碼錯誤，請再試一次")

    st.stop()  # 停止後續所有內容，直到登入成功

# ✅ 已登入，載入歷史資料
if "authenticated" in st.session_state and st.session_state.authenticated:
    print(st.session_state.authenticated)

# 獲取本機IP（保留供 log 顯示用）
def get_local_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # 嘗試連接到一個非內網 IP，不會真的發送資料，但可以取得正確的 local IP
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
    finally:
        s.close()
    return local_ip

LOCAL_IP = get_local_ip()
print(f"web啟動於IP：{LOCAL_IP}")


# ── Whisper 模型大小（統一在 app/utils/config.py 定義，只改那一處）──
from app.utils.config import WHISPER_MODEL_SIZE

# [改為呼叫 API 服務，不再硬性於啟動時佔用 GPU 記憶體]
# @st.cache_resource(show_spinner="📦 載入 Whisper medium 模型中，請稍候...")
# def _init_models_at_boot():
#     from app.audio.transcribe import get_model
#     whisper_model, whisper_device = get_model(WHISPER_MODEL_SIZE)
#     print(WHISPER_MODEL_SIZE)
#     return whisper_model, whisper_device
#
# # 啟動時就載入模型（之後重跑程式也不會重載）
# if "whisper_model" not in st.session_state:
#     _m, _d = _init_models_at_boot()
#     st.session_state.whisper_model = _m
#     st.session_state.whisper_device = _d

# 初始化流程步驟
if "step" not in st.session_state:
    st.session_state.step = 0
if "audio_folder" not in st.session_state:
    st.session_state.audio_folder = None
if "audio_upload_key" not in st.session_state:
    st.session_state.audio_upload_key = f"audio_upload_{time.time()}"
if "stt_done" not in st.session_state:
    st.session_state.stt_done = False
if "project_type" not in st.session_state:
    st.session_state.project_type = "開新專案"
if "last_project_type" not in st.session_state:
    st.session_state.last_project_type = None
if "clone_keyword_files" not in st.session_state:
    st.session_state.clone_keyword_files = []
if "unit_code" not in st.session_state:
    st.session_state.unit_code = '1'
if "user_split" not in st.session_state:
    st.session_state.user_split = None
if "user_split_confirme" not in st.session_state:
    st.session_state.user_split_confirme = False
if "step1_success" not in st.session_state:
    st.session_state.step1_success = False
if "step1_success_msg" not in st.session_state:
    st.session_state.step1_success_msg = ""
if "has_transcript" not in st.session_state:
    st.session_state.has_transcript = "否"

if "step1_success_clone" not in st.session_state:
    st.session_state.step1_success_clone = False
if "step1_success_msg_clone" not in st.session_state:
    st.session_state.step1_success_msg_clone = ""
if "step1_success_ts" not in st.session_state:
    st.session_state.step1_success_ts = False
if "step1_success_msg_ts" not in st.session_state:
    st.session_state.step1_success_msg_ts = ""

valid_pages = ["開新專案", "歷史結果查看"]

# 編輯跳轉法1：處理 URL 參數
page_param = st.query_params.get("page", None)
default_page = page_param[0] if isinstance(page_param, list) else page_param or "開新專案"
if default_page not in valid_pages:
    default_page = "開新專案"

# 編輯跳轉法2：處理強制跳頁flag（最關鍵邏輯）
if st.session_state.get("force_page_jump"):
    st.session_state.project_type = "開新專案"
    default_page = "開新專案"
    del st.session_state["force_page_jump"]

default_index = valid_pages.index(default_page)

# 若點"回首頁"強制跳轉
if st.session_state.get("go_home"):
    st.session_state.project_type = "開新專案"
    default_page = "開新專案"
    del st.session_state["go_home"]

default_index = valid_pages.index(default_page)

# ➤ 1. 側邊欄功能導航
with st.sidebar:
    st.sidebar.markdown("<h3 style='font-size: 36px; font-weight: bold; margin-bottom:-20px;'> 🧭 功能導航</h3>", unsafe_allow_html=True)
    st.markdown("""
        <style>
        section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] {
            width: fit-content !important;
            gap: 6px !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div {
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: 0 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label p {
            font-size: 20px !important;
        }
        </style>
    """, unsafe_allow_html=True)
    col_radio, col_btn = st.columns([1, 5])
    with col_radio:
        # st.markdown("<br>", unsafe_allow_html=True)
        project_type = st.radio(
            "功能導航",
            valid_pages,
            index=default_index,
            key="project_type",
            label_visibility="collapsed")
        print(f"radio 選擇project_type:{project_type}")
    with col_btn:
        if st.button("🏠", help="重新開始整個流程"): #回到頁首
            reset_project()
            for key in [
                "log_header_written", 
                "clone_initialized", 
                "clone_file_objs",
                "remove_clone_indices",
                "run_remove_clone",
                "clone_kw_initialized",
                "clone_kw_initialized_for",
                "clone_keyword_files",
                "remove_clone_kw_indices",
                "run_remove_clone_kw",
                "clone_prefilled",
                "step1_success",
                "step1_success_msg",
                "step1_success_clone",
                "step1_success_msg_clone",
                "step1_success_ts",
                "step1_success_msg_ts",
                "ts_uploader_token",
                "split_toggle",
                "start_stt"
                "df_results_query_triggered","last_df_filters",
                "success_msg","df_results_info","show_results","log_result_path",
                "history","df_results","keywords_dict","unit_code",
                "last_df_filters","df_results_filter_confirmed",
                "excel_bytes_filtered","export_filename_filtered","export_path_filtered","filtered_df_results_info",
                "filter_page","filter_page_size",
            ]:
                st.session_state.pop(key, None)
            st.session_state["go_home"] = True
            st.rerun()

# 3) **先算 clone 與否，再做清理**（非常關鍵）
#    is_clone_mode_now 放在這裡：任何清理前先決定當輪是否為 clone
# =========================
is_clone = (st.session_state.get("reuse_mode") == "audio_and_transcript")
st.session_state["is_clone"] = is_clone  # 若其他地方要讀

# 若使用者功能切換時，清理 session（放在 radio 後面立刻做）
if st.session_state.project_type != st.session_state.get("last_project_type"):
    print("⚠️ 功能切換，清空相關狀態")
    st.session_state.history_query_triggered = False
    for key in [
        "acceptance_id",
        "log_header_written",
        "uploaded_audio_paths",
        "uploaded_keywords_path",
        "df_results",
        "show_results",
        # step1
        "step1_success",
        "step1_success_msg",
        "step1_success_clone",
        "step1_success_msg_clone",
        "step1_success_ts",
        "step1_success_msg_ts",
        "ts_uploader_token",

        #step2
        "split_toggle",
        "start_stt"
        # step4
        "df_results_query_triggered",
        "last_df_filters",
        "success_msg",
        "df_results_info",
        "show_results",
        "log_result_path",
        "history",
        "df_results",
        "keywords_dict",
        "unit_code",
        "df_results_filter_confirmed",
        "excel_bytes_filtered",
        "export_filename_filtered",
        "export_path_filtered",
        "filtered_df_results_info",
        "show_filter",     # ← 必加
        # step_qa (AI質檢)
        "qa_done", "qa_results",
        "qa_show_filter",
        "qa_confirm_query", "qa_confirmed_status", "qa_confirmed_audio_ids",
        "qa_filter_confirmed", "qa_filter_excel_bytes", "qa_filter_export_filename",
        "qa_filter_export_path", "qa_filter_export_info",
        "qa_current_page", "qa_last_filter",
    ]:
        st.session_state.pop(key, None) #有key就刪，沒則不刪
    
    # 非 clone 才重置流程步驟，避免 clone 被誤清
    if not st.session_state["is_clone"]:
        st.session_state.step = 0
        st.session_state.stt_done = False

# 儲存當前功能為 last_project_type
st.session_state.last_project_type = st.session_state.project_type

with st.sidebar:
    if st.session_state.get("is_clone", False):
        if st.button("🆕 回新專案", help="清空已載入的歷史資料，回到初始狀態"):
            reset_project()
            for key in [
                "reuse_mode",
                "is_clone",
                #clone 模式的相關 flag 清除
                "log_header_written", 
                "clone_initialized", 
                "clone_file_objs",
                "remove_clone_indices",
                "run_remove_clone",

                "clone_kw_initialized",
                "clone_kw_initialized_for",
                "clone_keyword_files",
                "remove_clone_kw_indices",
                "run_remove_clone_kw",

                "clone_prefilled",
                # step1
                "step1_success",
                "step1_success_msg",
                "step1_success_clone",
                "step1_success_msg_clone",
                "step1_success_ts",
                "step1_success_msg_ts",
                "ts_uploader_token",
                #step2
                "split_toggle",
                "start_stt"
            ]:
                st.session_state.pop(key, None)
            st.success("✅ 已回開新專案")
            st.session_state["go_home"] = True #flag
            st.rerun()  # 強制重整頁面以應用 reset

# =========================
# 5) Step 0（開新專案頁）
# =========================
CODE_TO_UNIT = {"1": "服務中心", "2": "智能客服中心", "3": "直效行銷部"}
UNIT_TO_CODE = {v: k for k, v in CODE_TO_UNIT.items()}

if st.session_state.project_type == "開新專案":   
    st.markdown('<p style="font-size: 48px; font-weight: bold;">音檔檢核判讀 </p>', unsafe_allow_html=True)
    
    if st.session_state["is_clone"] and st.session_state.step >= 0:
        # ========== Step 0 Clone 模式 ==========    
        reuse_data = st.session_state.get("reuse_project_data") or {}
        src = reuse_data.get("原始受理編號") or reuse_data.get("acceptance_id")
        st.success(f"🔁 編輯歷史專案CLONE：{reuse_data['原始受理編號']}")#, 受理單位代碼：{reuse_data['受理單位代碼']}

        # 換了不同歷史案：重置 one-shot，並記下新的來源
        if src and st.session_state.get("clone_source") != src:
            st.session_state.clone_prefilled = False
            st.session_state.clone_source = src
            st.session_state.step = 0
            st.session_state.stt_done = False
            for k in [
                #step0
                "current_user",
                "acceptance_id","audio_folder","unit_code","unit_name","clone_prefilled",
                "audio_file_paths","transcript_paths",
                "uploaded_keywords_path","result_path",
                "log_header_written",
                "has_transcript","stt_done",
                "clone_transcript_paths","clone_ts_initialized_for",
                "remove_clone_ts_indices","run_remove_clone_ts",
                "step1_success_ts","step1_success_msg_ts","ts_uploader_token",
                #step3clone
                "clone_kw_initialized","clone_kw_initialized_for","clone_keyword_files",
                "remove_clone_kw_indices","run_remove_clone_kw",
                "log_keywords_path","uploaded_keywords",

                #step4
                "df_results_query_triggered","last_df_filters",
                "success_msg","df_results_info","show_results","log_result_path",
                "history","df_results","keywords_dict","unit_code",
                "last_df_filters","df_results_filter_confirmed",
                "excel_bytes_filtered","export_filename_filtered","export_path_filtered","filtered_df_results_info",
                # step_qa (AI質檢)
                "qa_done", "qa_results",
                "qa_show_filter",
                "qa_confirm_query", "qa_confirmed_status", "qa_confirmed_audio_ids",
                "qa_filter_confirmed", "qa_filter_excel_bytes", "qa_filter_export_filename",
                "qa_filter_export_path", "qa_filter_export_info",
                "qa_current_page", "qa_last_filter",
                "qa_clone_initialized", "qa_audioitem_path_temp", "qa_question_path_temp",
                "qa_settings_confirmed", "qa_audioitem_path", "qa_question_path",
            ]:
                st.session_state.pop(k, None)            

        # ---------- one-shot：只預填，不畫 UI ----------
        if not st.session_state.get("clone_prefilled", False):
            st.session_state.employee_id = reuse_data.get("員工編號", "")
            unit_code_from_history = str(reuse_data.get("受理單位代碼", "4"))
            st.session_state.unit_code = unit_code_from_history
            print(f"st.session_state.unit_code: {st.session_state.unit_code}, type: {type(st.session_state.unit_code)}")
            st.session_state.unit_name = CODE_TO_UNIT.get(unit_code_from_history, "未知")

            # 不論 transcript_source 為何，radio 一律自由選擇
            # 舊專案的檔案在「確定音檔單位」按鈕按下時才實際複製

            st.session_state.clone_prefilled = True

        # ---------- Clone 的 UI（每輪都渲染；使用者可改值） ----------
        st.markdown('<p style="font-size: 36px; font-weight: bold;">Step 0. 建立專案基本資訊</p>', unsafe_allow_html=True)
        st.text_input("請輸入員工編號", key="employee_id", max_chars=8)
        # --- 先確定員編 → 拿鎖 ---
        if st.button("確定員編"):
            emp = (st.session_state.get("employee_id") or "").strip()

            if not emp:
                st.warning("請先輸入員工編號")
            elif len(emp) != 8:
                st.warning("員工編號須為 8 碼，請重新輸入")
            else:
                st.session_state["current_user"] = emp
                st.success(f"歡迎 {emp}，您已取得使用權。")

        # --- 員編確認後才顯示單位選擇 ---
        if st.session_state.get("current_user") == st.session_state.get("employee_id"):

            print(">>> 渲染前 unit_code:", st.session_state.get("unit_code"),"dtype:", type(st.session_state.unit_code))
            print(">>> options:", list(CODE_TO_UNIT.keys()))
            unit_code = st.session_state.get("unit_code", "1")
            st.session_state.unit_code = unit_code
            st.selectbox(
                "請選擇本次音檔單位",
                options=list(CODE_TO_UNIT.keys()),
                key="unit_code",
                format_func=lambda c: f"{c} {CODE_TO_UNIT[c]}",
            )

            if st.button("確定音檔單位"):
                # 產生受理編號與資料夾
                unit_code = st.session_state.unit_code
                st.session_state.acceptance_id = f"{_now_tw():%Y%m%d_%H%M%S}_{unit_code}_c"
                st.session_state.step = 1

                log_folder_path = init_project_log_folder(st.session_state.acceptance_id)
                st.session_state.audio_folder = log_folder_path

                # 寫meta.json
                _write_meta(log_folder_path, {
                    "acceptance_id": st.session_state.acceptance_id,
                    "employee_id": st.session_state.employee_id,
                    "cloned_from": reuse_data.get("原始受理編號")
                })

                # 寫log
                append_log(st.session_state.acceptance_id, f"員工編號：{st.session_state.employee_id}")
                append_log(st.session_state.acceptance_id, f"受理編號：{st.session_state.acceptance_id}")
                append_log(st.session_state.acceptance_id, f"Clone 自：{reuse_data.get('原始受理編號')}")

                # ── Clone：不論 transcript_source，統一複製舊專案的逐字稿 + 音檔 ──
                _ts_folder = path_join(log_folder_path, "逐字稿")
                if not USE_GCS:
                    os.makedirs(_ts_folder, exist_ok=True)

                # 1) 複製逐字稿（.txt + .json）
                _old_transcripts = reuse_data.get("逐字稿路徑清單") or []
                _copied_ts = []
                for _src in _old_transcripts:
                    if not _src:
                        continue
                    _fname = _src.replace("\\", "/").split("/")[-1]
                    _dst = path_join(_ts_folder, _fname)
                    try:
                        if USE_GCS:
                            from app.utils.gcs import read_bytes as _rb
                            write_and_protect(_dst, _rb(_src))
                        else:
                            if os.path.exists(_src):
                                shutil.copy2(_src, _dst)
                            else:
                                print(f"⚠️ 找不到逐字稿：{_src}")
                                continue
                        _copied_ts.append(_dst)
                        append_log(st.session_state.acceptance_id, f"複製逐字稿：{_dst}")
                    except Exception as _e:
                        st.warning(f"⚠️ 無法複製逐字稿：{_fname} → {_e}")

                # 2) 複製音檔到專案根目錄
                _old_audio = reuse_data.get("音檔路徑清單") or []
                _copied_audio = []
                for _src in _old_audio:
                    if not _src:
                        continue
                    _fname = _src.replace("\\", "/").split("/")[-1]
                    _dst = path_join(log_folder_path, _fname)
                    try:
                        if USE_GCS:
                            from app.utils.gcs import read_bytes as _rb
                            write_and_protect(_dst, _rb(_src))
                        else:
                            if os.path.exists(_src):
                                shutil.copy2(_src, _dst)
                            else:
                                print(f"⚠️ 找不到音檔：{_src}")
                                continue
                        _copied_audio.append(_dst)
                        append_log(st.session_state.acceptance_id, f"複製音檔：{_dst}")
                    except Exception as _e:
                        st.warning(f"⚠️ 無法複製音檔：{_fname} → {_e}")

                # 3) 更新 session state
                _json_ts = [p for p in _copied_ts if p.lower().endswith(".json")]
                st.session_state.transcript_paths = _copied_ts
                st.session_state.stt_done = bool(_json_ts)   # 有 JSON 才算轉文字完成

                if _copied_audio:
                    st.session_state.audio_file_paths = _copied_audio
                    st.session_state.audio_file_names = [
                        p.replace("\\", "/").split("/")[-1] for p in _copied_audio
                    ]

                # 4) 寫入 meta.json（沿用舊 transcript_source 或標記 reuse）
                _old_src = reuse_data.get("逐字稿來源", "") or "reuse"
                try:
                    _update_meta_field(log_folder_path,
                        transcript_source=_old_src,
                        transcript_files=[p.replace("\\", "/").split("/")[-1] for p in _copied_ts])
                except Exception as _e:
                    st.warning(f"⚠️ 無法寫入逐字稿 meta：{_e}")

                st.session_state.uploaded_keywords_path = reuse_data.get("關鍵字路徑")
                st.session_state.result_path = reuse_data.get("比對結果")

                print(f"音檔路徑清單:{reuse_data.get('音檔路徑清單')}") #皆檔案路徑、非資料夾
                print(f"逐字稿路徑清單:{reuse_data.get('逐字稿路徑清單')}")
                print(f"關鍵字路徑:{reuse_data.get('關鍵字路徑')}")
                print(f"比對結果:{reuse_data.get('比對結果')}")
                st.rerun()  # 複製完成後刷新，顯示新受理編號與已帶入的檔案

        # Step 1～4 的共同標題區
        if "acceptance_id" in st.session_state:
            st.markdown(f"<p style='font-size:18px;'>🆔 新受理編號：{st.session_state.acceptance_id}</p>", unsafe_allow_html=True)    

    # ========== Step 0 非 Clone 模式 ==========    
    elif (not st.session_state.get("is_clone", False)) and st.session_state.step >= 0:
        st.markdown('<p style="font-size: 36px; font-weight: bold;">Step 0. 建立專案基本資訊</p>', unsafe_allow_html=True)
        
        # --- 1) 員編輸入（用 key 綁定，值留在 session）---
        st.text_input("請輸入員工編號", key="employee_id", max_chars=8, label_visibility="visible")

        # --- 2) 確定員編 ---
        if st.button("確定員編"):
            emp = (st.session_state.get("employee_id") or "").strip()

            if not emp:
                st.warning("請先輸入員工編號")
            elif len(emp) != 8:
                st.warning("員工編號須為 8 碼，請重新輸入")
            else:
                st.session_state["current_user"] = emp
                st.success(f"歡迎 {emp}，您已取得使用權。")

                # ✅ 這個動作只是改員編，不改單位。
                # 若已經有受理編號，讓畫面上的 unit_code 直接同步成「受理編號尾碼」，
                # 如此 selectbox 會維持原來的單位，不會跳回 1。
                if "acceptance_id" in st.session_state:
                    st.session_state.unit_code = unit_code_from_acceptance()  # ← 關鍵同步
                    write_meta_and_header(force_update_log=True)
                    st.info(f"已更新員編，單位不變（{CODE_TO_UNIT[st.session_state.unit_code]}），受理編號維持不變。")

        # --- 3) 單位選擇（員編確認後才可操作）---
        if st.session_state.get("current_user") == st.session_state.get("employee_id"):

            # 在建立 selectbox 之前，若還沒有 unit_code，或 acceptance_id 存在但兩者不一致，
            # 先以受理編號尾碼「校正」一次（避免顯示錯誤的預設 1）。
            acc_code = unit_code_from_acceptance()
            if "unit_code" not in st.session_state:
                st.session_state.unit_code = acc_code
            elif "acceptance_id" in st.session_state and st.session_state.unit_code not in CODE_TO_UNIT:
                st.session_state.unit_code = acc_code

            # 建立 selectbox：只用 key，**不傳 index / value** → 不會跳黃色警告
            st.selectbox(
                "請選擇本次音檔單位",
                options=list(CODE_TO_UNIT.keys()),
                key="unit_code",
                format_func=lambda c: f"{c} {CODE_TO_UNIT[c]}",
            )

            # 使用者想改單位才按這顆按鈕
            if st.button("確定音檔單位"):
                new_code = st.session_state.unit_code
                curr_acc = st.session_state.get("acceptance_id")
                curr_code = curr_acc.rsplit("_", 1)[-1] if curr_acc else None

                if curr_acc and curr_code == new_code:
                    # 單位沒變：受理編號不變，只覆寫 meta ＆ 記更新
                    write_meta_and_header(force_update_log=True)
                    st.info("已更新員編，單位不變，受理編號維持不變。")
                else:
                    # 單位變或尚未建立：建立新受理編號 + 新資料夾，寫 header
                    for k in [
                        "audio_folder", "audio_file_paths", "audio_file_names",
                        "transcript_paths", "uploaded_keywords_path", "result_path",
                        "df_results", "show_results"
                    ]:
                        st.session_state.pop(k, None)

                    new_acc = f"{_now_tw():%Y%m%d_%H%M%S}_{new_code}"
                    st.session_state.acceptance_id = new_acc
                    st.session_state.step = max(st.session_state.step, 1)
                    st.session_state.stt_done = False
                    st.session_state.audio_upload_key = f"audio_upload_{time.time()}"

                    write_meta_and_header(force_update_log=False)
                    st.success(f"已建立新專案：{new_acc}")
            
        # --- 4) 顯示目前受理編號 ---
        if "acceptance_id" in st.session_state:
            st.markdown(f"<p style='font-size:18px;'>🆔 受理編號： {st.session_state.acceptance_id}</p>", unsafe_allow_html=True)

    # ========== 逐字稿來源選擇 & 音檔/逐字稿上傳 ==========
    # 只有在 Step 0 完成後（有 acceptance_id）才顯示
    if "acceptance_id" in st.session_state:
        # === 是否已有逐字稿？ ===
        _col_label, _col_radio = st.columns([2, 8])
        with _col_label:
            st.markdown('<p style="font-size: 18px; padding-top: 8px;">是否已有逐字稿?</p>', unsafe_allow_html=True)
        with _col_radio:
            # ── 原 Clone 模式鎖定邏輯（暫時取消，如需恢復請移除下方註解並刪除 always-editable radio）──
            # _is_clone_mode = st.session_state.get("is_clone", False)
            # if _is_clone_mode:
            #     _clone_ts_src = (st.session_state.get("reuse_project_data") or {}).get("逐字稿來源", "")
            #     if _clone_ts_src == "upload":
            #         has_transcript_val = "是，請上傳逐字稿"
            #         st.radio("是否已有逐字稿?", options=["否，請上傳音檔", "是，請上傳逐字稿"],
            #                  horizontal=True, key="has_transcript",
            #                  label_visibility="collapsed", disabled=True,
            #                  help="Clone 模式：沿用原專案「上傳逐字稿」，不可切換")
            #         st.caption("⚠️ Clone 模式：原專案為上傳逐字稿，不可切換")
            #     else:
            #         has_transcript_val = "否，請上傳音檔"
            #         st.radio("是否已有逐字稿?", options=["否，請上傳音檔", "是，請上傳逐字稿"],
            #                  horizontal=True, key="has_transcript",
            #                  label_visibility="collapsed", disabled=True,
            #                  help="Clone 模式：沿用原專案「上傳音檔」，不可切換")
            #         st.caption("⚠️ Clone 模式：原專案為上傳音檔，不可切換")
            # else:
            #     has_transcript_val = st.radio(
            #         "是否已有逐字稿?",
            #         options=["否，請上傳音檔", "是，請上傳逐字稿"],
            #         horizontal=True,
            #         key="has_transcript",
            #         label_visibility="collapsed"
            #     )

            # ── 目前：不論 Clone 與否，都允許自由切換 ──
            has_transcript_val = st.radio(
                "是否已有逐字稿?",
                options=["否，請上傳音檔", "是，請上傳逐字稿"],
                horizontal=True,
                key="has_transcript",
                label_visibility="collapsed"
            )

            # ── 偵測切換：清除舊路徑所有下游狀態 ──
            _prev_ts_val = st.session_state.get("_prev_has_transcript")
            if _prev_ts_val is not None and _prev_ts_val != has_transcript_val:
                _kw_qa_states = [
                    "df_results_query_triggered", "last_df_filters", "success_msg",
                    "df_results_info", "show_results", "log_result_path",
                    "df_results", "keywords_dict", "df_results_filter_confirmed",
                    "excel_bytes_filtered", "export_filename_filtered",
                    "export_path_filtered", "filtered_df_results_info",
                    "qa_done", "qa_results", "qa_show_filter",
                    "qa_confirm_query", "qa_confirmed_status", "qa_confirmed_audio_ids",
                    "qa_filter_confirmed", "qa_filter_excel_bytes",
                    "qa_filter_export_filename", "qa_filter_export_path", "qa_filter_export_info",
                    "qa_current_page", "qa_last_filter", "qa_clone_initialized",
                    "qa_audioitem_path_temp", "qa_question_path_temp",
                    "qa_settings_confirmed", "qa_audioitem_path", "qa_question_path",
                ]
                if "是" in has_transcript_val:
                    # 切到「上傳逐字稿」：清除音檔步驟 + STT + 下游，強制重新帶入原專案逐字稿
                    _to_clear = _kw_qa_states + [
                        "stt_done", "transcript_paths",
                        "step1_success", "step1_success_msg",
                        "step1_success_clone", "step1_success_msg_clone",
                        "audio_file_paths",
                        "clone_ts_initialized_for",
                    ]
                    for _k in _to_clear:
                        st.session_state.pop(_k, None)
                else:
                    # 切到「上傳音檔」：清除逐字稿步驟 + 下游，還原 clone 已複製的逐字稿
                    _to_clear = _kw_qa_states + [
                        "stt_done", "transcript_paths",
                        "step1_success_ts", "step1_success_msg_ts",
                        "ts_uploader_token",
                        "clone_transcript_paths", "clone_ts_initialized_for",
                        "remove_clone_ts_indices", "run_remove_clone_ts",
                    ]
                    for _k in _to_clear:
                        st.session_state.pop(_k, None)
                    # 還原：從 clone 資料夾的「逐字稿」子目錄重新載入
                    _audio_folder = st.session_state.get("audio_folder", "")
                    _reuse = st.session_state.get("reuse_project_data") or {}
                    _orig_ts_list = [p for p in (_reuse.get("逐字稿路徑清單") or [])
                                     if p and p.lower().endswith((".txt", ".json"))]
                    if _orig_ts_list:
                        st.session_state.transcript_paths = _orig_ts_list
                        st.session_state.stt_done = any(p.lower().endswith(".json") for p in _orig_ts_list)
                st.session_state["_prev_has_transcript"] = has_transcript_val
                st.rerun()
            else:
                st.session_state["_prev_has_transcript"] = has_transcript_val

        # ==================== 若有逐字稿：直接上傳 ====================
        if "是" in has_transcript_val:
            import re as _re, json as _json
            from app.qa.qa_agent import txt_to_json as _txt_to_json


            st.markdown('<p style="font-size: 36px; font-weight: bold;">Step 1. 上傳逐字稿</p>', unsafe_allow_html=True)

            # ── token 初始化（用來 reset file_uploader widget） ──
            if "ts_uploader_token" not in st.session_state:
                st.session_state.ts_uploader_token = f"ts_upload_{int(time.time()*1000)}"

            # ── 上傳器（置頂） ──
            uploaded_transcripts = st.file_uploader(
                "請上傳逐字稿（.txt 格式，支援多檔）",
                type=["txt"],
                accept_multiple_files=True,
                key=st.session_state.ts_uploader_token,
                label_visibility="collapsed"
            )

            # ── Clone 模式：已帶入逐字稿清單（可刪除，可補上傳） ──
            if st.session_state.get("is_clone"):
                _reuse_key = reuse_data.get("原始受理編號", "") if st.session_state.get("is_clone") else ""

                # 初始化（換專案或首次進入時重新抓）
                if st.session_state.get("clone_ts_initialized_for") != _reuse_key:
                    _orig_txts = [p for p in (reuse_data.get("逐字稿路徑清單") or [])
                                  if p and p.lower().endswith(".txt")]
                    st.session_state.clone_transcript_paths = _orig_txts.copy()
                    st.session_state.clone_ts_initialized_for = _reuse_key
                    st.session_state.remove_clone_ts_indices = set()
                    st.session_state.run_remove_clone_ts = False

                # 執行刪除
                if st.session_state.get("run_remove_clone_ts"):
                    _to_rm = st.session_state.get("remove_clone_ts_indices", set())
                    st.session_state.clone_transcript_paths = [
                        p for i, p in enumerate(st.session_state.clone_transcript_paths)
                        if i not in _to_rm
                    ]
                    st.session_state.remove_clone_ts_indices = set()
                    st.session_state.run_remove_clone_ts = False

                # 顯示清單 + ❌
                _clone_ts_list = st.session_state.get("clone_transcript_paths", [])
                if _clone_ts_list:
                    st.markdown("🔁 載入歷史逐字稿：")
                    for _idx, _cp in enumerate(_clone_ts_list):
                        _c1, _c2 = st.columns([8, 1])
                        with _c1:
                            st.markdown(f"📄 **{os.path.basename(_cp)}**")
                        with _c2:
                            if st.button("❌", key=f"remove_clone_ts_{_idx}"):
                                st.session_state.remove_clone_ts_indices = {_idx}
                                st.session_state.run_remove_clone_ts = True
                                st.rerun()
            else:
                _clone_ts_list = []

            # ── 已選檔案總計提示 ──
            _total_ts_count = len(_clone_ts_list if st.session_state.get("is_clone") else []) + len(uploaded_transcripts or [])
            if _total_ts_count > 0:
                st.markdown(f"**已選 {_total_ts_count} 個逐字稿**")

            # ── 成功 banner（確定後顯示） ──
            _ts_banner_slot = st.empty()
            if st.session_state.get("step1_success_ts"):
                _ts_banner_slot.success(st.session_state.step1_success_msg_ts)

            # ── 兩欄按鈕：左確定、右重新上傳 ──
            _ts_msg_ph = st.empty()
            _ts_left, _ts_right = st.columns([1, 1])
            with _ts_left:
                if st.button("確定使用逐字稿", disabled=st.session_state.get("step1_success_ts", False)):
                    _clone_ts_confirm = st.session_state.get("clone_transcript_paths", []) if st.session_state.get("is_clone") else []
                    _has_clone = bool(_clone_ts_confirm)
                    _has_upload = bool(uploaded_transcripts)

                    if not _has_clone and not _has_upload:
                        _ts_msg_ph.warning("請至少上傳一個逐字稿。")
                    else:
                        _proj_folder = init_project_log_folder(st.session_state.acceptance_id)
                        st.session_state.audio_folder = _proj_folder
                        _ts_folder = path_join(_proj_folder, "逐字稿")
                        if not USE_GCS:
                            os.makedirs(_ts_folder, exist_ok=True)
                        _saved_ts = []
                        _json_count = 0

                        # 處理 clone 帶入的逐字稿（從來源路徑複製）
                        for _src in _clone_ts_confirm:
                            # 檢查檔案存在（GCS / 本機通用）
                            if USE_GCS:
                                if not gcs_exists(_src):
                                    continue
                                _content = gcs_read_bytes(_src)
                            else:
                                if not os.path.exists(_src):
                                    continue
                                with open(_src, "rb") as _f:
                                    _content = _f.read()
                            _fname = _src.split("/")[-1].split("\\")[-1]
                            _dst = path_join(_ts_folder, _fname)
                            write_and_protect(_dst, _content)
                            append_log(st.session_state.acceptance_id, f"複製逐字稿：{_dst}")
                            _saved_ts.append(_dst)
                            try:
                                _jdata = _txt_to_json(_content, _fname)
                                # JSON 檔名 = txt 檔名直接換副檔名（避免重複拼 _transcript_openaiwhisper_）
                                _jdst = path_join(_ts_folder, os.path.splitext(_fname)[0] + ".json")
                                write_and_protect(_jdst, _json.dumps(_jdata, ensure_ascii=False, indent=2).encode("utf-8"))
                                _json_count += 1
                            except Exception as _je:
                                st.warning(f"⚠️ 無法產生 JSON：{_fname} → {_je}")

                        # 處理新上傳的逐字稿
                        for _t in (uploaded_transcripts or []):
                            _content = _t.read()
                            _dst = path_join(_ts_folder, _t.name)
                            write_and_protect(_dst, _content)
                            append_log(st.session_state.acceptance_id, f"上傳逐字稿：{_dst}")
                            _saved_ts.append(_dst)
                            try:
                                _jdata = _txt_to_json(_content, _t.name)
                                # JSON 檔名 = txt 檔名直接換副檔名（避免重複拼 _transcript_openaiwhisper_）
                                _jdst = path_join(_ts_folder, os.path.splitext(_t.name)[0] + ".json")
                                write_and_protect(_jdst, _json.dumps(_jdata, ensure_ascii=False, indent=2).encode("utf-8"))
                                _json_count += 1
                            except Exception as _je:
                                st.warning(f"⚠️ 無法產生 JSON：{_t.name} → {_je}")

                        transcript_state = reconcile_project_transcript_state(
                            _proj_folder,
                            _saved_ts,
                            log_id=st.session_state.acceptance_id,
                        )
                        retained_audio_paths = transcript_state["audio_paths"]
                        retained_transcript_paths = transcript_state["transcript_paths"]

                        st.session_state.stt_done = bool(retained_transcript_paths)
                        st.session_state.transcript_paths = retained_transcript_paths
                        st.session_state.audio_file_paths = retained_audio_paths
                        st.session_state.audio_file_names = [
                            p.split("/")[-1].split("\\")[-1] for p in retained_audio_paths
                        ]
                        try:
                            _update_meta_field(_proj_folder, transcript_source="upload",
                                transcript_files=[p.split("/")[-1].split("\\")[-1] for p in retained_transcript_paths],
                                audio_paths=retained_audio_paths,
                                audio_names=st.session_state.audio_file_names)
                        except Exception as _e:
                            st.warning(f"⚠️ 無法寫入 meta.json：{_e}")

                        _ts_file_lines = [f"• {p.split('/')[-1].split(chr(92))[-1]}" for p in _saved_ts]
                        st.session_state.step1_success_ts = True
                        st.session_state.step1_success_msg_ts = (
                            f"✅ 已確認 {len(_saved_ts)} 個逐字稿：\n\n" +
                            "  \n".join(_ts_file_lines)
                        )
                        st.rerun()

            with _ts_right:
                if st.button("重新上傳", key="ts_reupload_btn", help="清空已確認的逐字稿，重新選擇"):
                    # 清除 banner 狀態
                    st.session_state.step1_success_ts = False
                    st.session_state.step1_success_msg_ts = ""

                    # 刪除 逐字稿/ 子資料夾內的所有檔案
                    _au_folder = st.session_state.get("audio_folder")
                    if _au_folder and not USE_GCS:
                        _del_ts_folder = os.path.join(_au_folder, "逐字稿")
                        if os.path.isdir(_del_ts_folder):
                            import glob as _glob, stat as _stat
                            for _dp in _glob.glob(os.path.join(_del_ts_folder, "*")):
                                try:
                                    os.chmod(_dp, _stat.S_IWRITE)
                                    os.remove(_dp)
                                    append_log(st.session_state.acceptance_id, f"刪除逐字稿：{_dp}")
                                except Exception:
                                    pass

                    # 清除 session 狀態
                    for _k in ["stt_done", "transcript_paths"]:
                        st.session_state.pop(_k, None)

                    # 清空 clone 逐字稿清單：保持 initialized 狀態避免重新從歷史載入
                    _rk = st.session_state.get("reuse_project_data", {}).get("原始受理編號", "")
                    st.session_state.clone_ts_initialized_for = _rk
                    st.session_state.clone_transcript_paths = []
                    st.session_state.remove_clone_ts_indices = set()
                    st.session_state.run_remove_clone_ts = False

                    # 重置 uploader widget（換 token）
                    _old_ts_key = st.session_state.ts_uploader_token
                    st.session_state.ts_uploader_token = f"ts_upload_{int(time.time()*1000)}"
                    st.session_state.pop(_old_ts_key, None)

                    st.rerun()

        # ==================== 若無逐字稿：音檔上傳 + STT ====================
        else:  # "是" not in has_transcript_val
            st.markdown('<p style="font-size: 36px; font-weight: bold;">Step 1. 上傳音檔</p>', unsafe_allow_html=True)
            
            # ========== Step 1 Clone ==========
            if st.session_state["is_clone"]:
                # 先確保有控制widget token
                if "uploader_token" not in st.session_state:
                    st.session_state.uploader_token = f"audio_upload_{int(time.time()*1000)}" #控制鍵

                # 1 file_uploader 讓使用者額外加檔
                uploaded_files = st.file_uploader(
                    "請上傳音檔（支援 MP3, MP4, WAV, M4A；上限200MB）",
                    type=["mp3", "mp4", "wav", "m4a"],
                    accept_multiple_files=True,
                    key=st.session_state.uploader_token, #用控制變數當真正的 widget key
                    label_visibility="collapsed"
                )

                # 2 每次編輯都會重新載入歷史專案
                reuse_data = st.session_state.get("reuse_project_data", {})
                audio_paths = reuse_data.get("音檔路徑清單", [])

                # 初始化 clone 模式的檔案物件
                if not st.session_state.get("clone_initialized", False):

                    st.session_state.clone_file_objs = []
                    for path in audio_paths:
                        if not path:
                            continue
                        fname = path.replace("\\", "/").split("/")[-1]
                        try:
                            if USE_GCS:
                                raw = gcs_read_bytes(path)
                            else:
                                if not os.path.exists(path):
                                    continue
                                with open(path, "rb") as f:
                                    raw = f.read()
                            file_obj = io.BytesIO(raw)
                            file_obj.name = fname
                            st.session_state.clone_file_objs.append(file_obj)
                            print(f"✅ clone_file_obj: {file_obj.name}, {len(file_obj.getbuffer()) / 1024 / 1024:.1f} MB")
                        except Exception as _e:
                            print(f"⚠️ 無法讀取音檔 {fname}: {_e}")
                    st.session_state.clone_initialized = True

                # 3 初始化移除用的 session_state
                if "remove_clone_indices" not in st.session_state:
                    st.session_state.remove_clone_indices = set()
                if "run_remove_clone" not in st.session_state:
                    st.session_state.run_remove_clone = False

                # 如果有移除指令就先執行
                if st.session_state.run_remove_clone:

                    to_remove = set(st.session_state.remove_clone_indices)  # 已是 set，但保險再包一次
                    st.session_state.clone_file_objs = [
                        obj for i, obj in enumerate(st.session_state.clone_file_objs)
                        if i not in to_remove
                    ]

                    st.session_state.remove_clone_indices.clear()
                    st.session_state.run_remove_clone = False

                # 顯示 clone 檔案清單與移除按鈕
                st.markdown("🔁 載入歷史音檔：")
                for idx, f in enumerate(st.session_state.clone_file_objs):
                    col1, col2 = st.columns([8, 1])
                    with col1:
                        st.markdown(f"📄 **{f.name}** ({len(f.getbuffer()) / 1024 / 1024:.1f} MB)")
                    with col2:
                        if st.button("❌", key=f"remove_clone_{idx}"):
                            st.session_state.remove_clone_indices.add(idx)
                            st.session_state.run_remove_clone = True
                            st.rerun()  # 🔁 強制重新執行（立即反映）
                        
                # ---------------- 顯示「已選擇檔案」區（合併 clone + 剛上傳） ----------------
                # 先把 uploaded_files 轉成 BytesIO（方便重複讀）
                processed_uploaded = []
                if uploaded_files:
                    for uf in uploaded_files:
                        raw = uf.read()
                        bio = BytesIO(raw)
                        bio.name = getattr(uf, "name", "unnamed")
                        processed_uploaded.append(bio)

                # 合併要給使用者看的清單：先 clone，再新上傳
                combined_for_display = []
                combined_for_display.extend(st.session_state.clone_file_objs or [])
                combined_for_display.extend(processed_uploaded or [])

                if combined_for_display:
                    # 計算總大小與總時長
                    total_seconds = 0.0
                    total_size_mb = 0.0
                    st.markdown(f"**已選 {len(combined_for_display)} 個音檔：**")
                    for obj in combined_for_display:
                        # obj 可能是 BytesIO（clone）或剛建立的 BytesIO（uploaded）
                        # 取 bytes 與大小
                        try:
                            data_bytes = obj.getvalue()
                        except Exception:
                            try:
                                obj.seek(0)
                                data_bytes = obj.read()
                            except Exception:
                                data_bytes = b""
                        size_mb = len(data_bytes) / 1024 / 1024
                        dur = get_audio_duration_seconds(BytesIO(data_bytes)) or 0.0
                        total_size_mb += size_mb
                        total_seconds += dur
                        st.markdown(f"• **{getattr(obj, 'name', 'unnamed')}** ({size_mb:.1f} MB · {format_duration(dur)})")

                    # 顯示總計
                    st.markdown(f"**總計大小 {total_size_mb:.1f} MB · 總計長度 {format_duration(total_seconds)}**")
                else:
                    st.info("尚未選擇音檔。請點 Browse files 或拖曳上傳音檔。")


                # ─── 2) 全寬 banner 區（放在整個頁面最上方，所有 Step 區塊之前） ───
                banner_slot = st.empty()  # 這就是你要的「全平 placeholder」
                if st.session_state.get("step1_success_clone"):
                    banner_slot.success(st.session_state.step1_success_msg_clone)

                # 4 兩顆按鈕（左：重新上傳、右：確定使用）
                msg_ph = st.empty() 
                left, right = st.columns([1, 1])
                with left:
                    if st.button("確定使用音檔", disabled=st.session_state.get("step1_success_clone", False)):
                        # (1) 合併檔案並去重
                        combined = []
                        # clone_file_objs 已是 BytesIO，可直接 extend
                        if st.session_state.clone_file_objs:
                            combined.extend(st.session_state.clone_file_objs)
                        # processed_uploaded 是 BytesIO
                        if processed_uploaded:
                            combined.extend(processed_uploaded)
                        final_files = dedup_by_name(combined)

                        if not final_files:
                            msg_ph.warning("請至少上傳一個音檔。")
                        else:
                            # (2) 寫到專案資料夾
                            log_folder_path = init_project_log_folder(st.session_state.acceptance_id)
                            st.session_state.audio_folder = log_folder_path

                            saved_paths = []
                            for fobj in final_files:
                                dst = path_join(log_folder_path, getattr(fobj, "name", "unnamed"))
                                try:
                                    data_bytes = fobj.getvalue()
                                except Exception:
                                    try:
                                        fobj.seek(0)
                                        data_bytes = fobj.read()
                                    except Exception:
                                        data_bytes = b""
                                write_and_protect(dst, data_bytes)
                                append_log(st.session_state.acceptance_id, f"上傳音檔：{dst}")
                                saved_paths.append(dst)

                            # (3) 用統一命名寫回 session（Step 2 只看這兩個鍵）
                            media_state = reconcile_project_media_state(
                                log_folder_path,
                                saved_paths,
                                log_id=st.session_state.acceptance_id,
                            )
                            saved_paths = media_state["audio_paths"]
                            retained_transcript_paths = media_state["transcript_paths"]
                            covered_audio_basenames = media_state["covered_audio_basenames"]

                            def _audio_variant_base(_path: str) -> str:
                                return os.path.splitext(_path.split("/")[-1].split("\\")[-1])[0]

                            confirmed_audio_basenames = {
                                _audio_variant_base(_path) for _path in saved_paths
                            }

                            st.session_state.audio_file_paths = saved_paths
                            st.session_state.audio_file_names = [p.split("/")[-1].split("\\")[-1] for p in saved_paths]
                            st.session_state.transcript_paths = retained_transcript_paths

                            # (4) 寫入 meta.json
                            try:
                                _update_meta_field(log_folder_path,
                                    audio_names=st.session_state.audio_file_names,
                                    audio_paths=saved_paths,
                                    transcript_files=[p.split("/")[-1].split("\\")[-1] for p in retained_transcript_paths],
                                    transcript_source="reuse" if retained_transcript_paths else "")
                            except Exception as e:
                                st.warning(f"⚠️ 無法寫入 meta.json：{e}")

                            # (5) 顯示成功訊息
                            total_saved_seconds = 0.0
                            total_saved_size = 0.0
                            file_lines = []
                            for p in saved_paths:
                                try:
                                    b = gcs_read_bytes(p) if USE_GCS else open(p, "rb").read()
                                    dur = get_audio_duration_seconds(BytesIO(b)) or 0.0
                                    size_mb = len(b) / 1024 / 1024
                                except Exception:
                                    dur = 0.0
                                    size_mb = 0.0
                                total_saved_seconds += dur
                                total_saved_size += size_mb
                                fname = p.split("/")[-1].split("\\")[-1]
                                file_lines.append(f"• {fname} ({format_duration(dur)})")
                            file_names = "  \n".join(file_lines)

                            st.session_state.step1_success_clone = True
                            st.session_state.step1_success_msg_clone = (
                                f"✅ 已上傳 {len(saved_paths)} 個音檔（總計大小 {total_saved_size:.1f} MB · 總計長度: {format_duration(total_saved_seconds)}）：\n\n{file_names}"
                            )

                            # (6) 使用者明確確認音檔，強制重新轉錄（stt_done = False）
                            st.session_state.stt_done = False
                            st.session_state.pop("transcript_paths", None)
                            st.rerun()
                with right:
                    if st.button("重新上傳", help="清空目前已選與已存音檔，重新選擇"):
                        # 只有「重新上傳」會清除 banner
                        st.session_state.step1_success_clone = False
                        st.session_state.step1_success_msg_clone = ""

                        # (1) 刪除專案資料夾內音檔
                        audio_folder = st.session_state.get("audio_folder")
                        if audio_folder:
                            clean_project_media(
                                project_folder=audio_folder,
                                log_id=st.session_state.acceptance_id
                            )
                        # (2) 寫入 meta.json
                        try:
                            _update_meta_field(audio_folder,
                                audio_names=None,
                                audio_paths=None)
                        except Exception as e:
                            msg_ph.warning(f"⚠️ 無法寫入 meta.json：{e}")

                        # (3) 清空 session 旗標選擇
                        for k in ["audio_file_paths",
                                  "audio_file_names",
                                  "stt_done",
                                  "step1_success_msg_clone"
                                  ]:
                            st.session_state.pop(k, None)
                        st.session_state.stt_btn_disabled = False
                        # 清 clone 暫存：保持 initialized=True 避免重新從歷史載入
                        st.session_state.clone_initialized = True
                        st.session_state.clone_file_objs = []
                        st.session_state.remove_clone_indices = set()
                        st.session_state.run_remove_clone = False
                        
                        # (4) 重新上傳：換 token（而不是動到同名 widget key），再 rerun
                        old_key = st.session_state.uploader_token
                        st.session_state.uploader_token = f"audio_upload_{int(time.time()*1000)}"
                        st.session_state.pop(old_key, None)   # 可選：移除舊 widget 的值
                        
                        # (5) 立即重繪，回到 Browse files 空白
                        st.rerun()
                    


            # ========== Step 1 非 Clone ==========
            else:  # not is_clone
                if "uploader_token" not in st.session_state:
                    st.session_state.uploader_token = f"audio_upload_{int(time.time()*1000)}"

                # 1. 上傳音檔區
                uploaded_files = st.file_uploader(
                    "請上傳音檔（支援 MP3, MP4, WAV, M4A；上限200MB）",
                    type=["mp3", "mp4", "wav", "m4a","MPEG4"],
                    accept_multiple_files=True,  # 允許多檔上傳
                    key=st.session_state.uploader_token,
                    label_visibility="collapsed", #visible, hidden
                )

                # 3) 立即解析已選檔案（轉成 BytesIO 保存，方便重複讀取）
                processed_uploaded_files = []  # list of BytesIO objects with .name
                if uploaded_files:
                    for uf in uploaded_files:
                        # 讀一次 bytes，建立 BytesIO（之後可以重複用）
                        raw = uf.read()
                        bio = BytesIO(raw)
                        bio.name = getattr(uf, "name", "unnamed")
                        processed_uploaded_files.append(bio)

                # 4) 在 UI 顯示已選檔案的大小與時長，並計算總時長
                if processed_uploaded_files:
                    st.markdown(f"**已選 {len(processed_uploaded_files)} 個音檔：**")
                    total_seconds = 0.0
                    total_size = 0.0
                    for bio in processed_uploaded_files:
                        dur = get_audio_duration_seconds(bio)   # 可能為 None
                        dur_for_sum = dur if (dur is not None) else 0.0
                        total_seconds += dur_for_sum
                        size_mb = get_size_mb_from_bytes(bio.getvalue())
                        size_for_sum = size_mb if (size_mb is not None) else 0.0
                        total_size += size_for_sum
                        st.markdown(f"• **{bio.name}** ({size_mb:.1f} MB · {format_duration(dur)})")
                    # 顯示總計長度（醒目）
                    st.markdown(f"**總計大小 {total_size:.1f} MB · 總計長度 {format_duration(total_seconds)}**")

                else:
                    st.info("尚未選擇音檔。請點 Browse files 或拖曳上傳音檔。")

                # ─── 2) 全寬 banner 區（放在整個頁面最上方，所有 Step 區塊之前） ───
                banner_slot = st.empty()  # 這就是你要的「全平 placeholder」
                if st.session_state.get("step1_success"):
                    banner_slot.success(st.session_state.step1_success_msg)

                # 4 兩顆按鈕（左：重新上傳、右：確定使用）
                msg_ph = st.empty() 
                left, right = st.columns([1, 1])
                with left:
                    if st.button("確定使用音檔", disabled=st.session_state.get("step1_success", False)):
                        if not processed_uploaded_files:
                            msg_ph.warning("請至少上傳一個音檔。")
                        else:
                            # (1) 上傳檔案並去重
                            final_files = dedup_by_name(processed_uploaded_files)
                            # (2) 寫到專案資料夾
                            log_folder_path = init_project_log_folder(st.session_state.acceptance_id)
                            st.session_state.audio_folder = log_folder_path

                            saved_paths = []
                            for f in final_files:
                                dst = path_join(log_folder_path, f.name)
                                write_and_protect(dst, f.read())
                                append_log(st.session_state.acceptance_id, f"上傳音檔：{dst}")
                                saved_paths.append(dst)

                            # (3) 用統一命名寫回 session
                            st.session_state.audio_file_paths = saved_paths             # ✅ 之後所有流程都用這個
                            st.session_state.audio_file_names = [p.split("/")[-1].split("\\")[-1] for p in saved_paths]

                            # (4) 寫入 meta.json
                            try:
                                _update_meta_field(log_folder_path,
                                    audio_names=st.session_state.audio_file_names,
                                    audio_paths=saved_paths)
                            except Exception as e:
                                msg_ph.warning(f"⚠️ 無法寫入 meta.json：{e}")

                            # (5) 顯示成功訊息（同時計算已儲存檔案的總時長）
                            total_saved_seconds = 0.0
                            file_lines = []
                            for p in saved_paths:
                                try:
                                    b = gcs_read_bytes(p) if USE_GCS else open(p, "rb").read()
                                    dur = get_audio_duration_seconds(BytesIO(b)) or 0.0
                                except Exception:
                                    dur = 0.0
                                total_saved_seconds += dur
                                fname = p.split("/")[-1].split("\\")[-1]
                                file_lines.append(f"• {fname} ({format_duration(dur)})")
                            file_names = "  \n".join(file_lines)

                            st.session_state.step1_success = True
                            st.session_state.step1_success_msg = (
                                f"✅ 已上傳 {len(saved_paths)} 個音檔（總計大小 {total_size:.1f} MB · 總計長度: {format_duration(total_saved_seconds)}）：\n\n{file_names}"
                            )
                            # (6) 標記完成，不需要改 step
                            st.session_state.stt_done = False
                            st.session_state.stt_btn_disabled = False
                            st.rerun()
                    
                with right:
                    if st.button("重新上傳", help="清空目前已存/已選音檔，回到空白"):
                        # 只有「重新上傳」會清除 banner
                        st.session_state.step1_success = False
                        st.session_state.step1_success_msg = ""

                        # (1) 刪除專案資料夾內音檔
                        audio_folder = st.session_state.get("audio_folder")
                        if audio_folder:
                            clean_project_media(
                                project_folder=audio_folder,
                                log_id=st.session_state.acceptance_id
                            )

                        # (2) 寫入 meta.json
                        try:
                            _update_meta_field(audio_folder,
                                audio_names=None,
                                audio_paths=None)
                        except Exception as e:
                            msg_ph.warning(f"⚠️ 無法寫入 meta.json：{e}")

                        # (3) 清空目前選擇
                        for k in ["audio_file_paths", 
                                  "audio_file_names",
                                  "stt_done",
                                  "transcript_paths"
                                  ]:
                            st.session_state.pop(k, None)
                        st.session_state.stt_btn_disabled = False

                        # (4) 重置 uploader（換 key）
                        old_key = st.session_state.uploader_token
                        st.session_state.uploader_token = f"audio_upload_{int(time.time()*1000)}"
                        st.session_state.pop(old_key, None)  # 可選，丟掉舊 widget 的值
                        msg_ph.empty()

                        # (5) 立即重繪，回到 Browse files 空白
                        st.rerun()

            # ========== Step 2: 語音轉文字（STT） ==========
            st.markdown('----------------------------------')
            st.markdown('<p style="font-size: 36px; font-weight: bold;">Step 2. 語音轉文字</p>', unsafe_allow_html=True)

            
            # 舊專案資訊（可能為空）
            reuse_data = st.session_state.get("reuse_project_data", {})
            reuse_main_names = [p.split("/")[-1].split("\\")[-1] for p in reuse_data.get("音檔路徑清單", [])
                                if not (p.endswith("_left.wav") or p.endswith("_right.wav"))]
            original_user_split = reuse_data.get("切角色模式", "unknown")

            # 目前實際使用的主檔名清單（Step1 已寫入 session）
            current_names = st.session_state.get("audio_file_names", [])
            
            # 建立逐字稿子資料夾
            project_folder = st.session_state.audio_folder
            transcript_folder = path_join(project_folder, "逐字稿")
            if not USE_GCS:
                os.makedirs(transcript_folder, exist_ok=True)

            user_split = st.toggle("是否自動分音軌", value=False, key="split_toggle")

            if "stt_btn_disabled" not in st.session_state:
                st.session_state.stt_btn_disabled = False

            # 顯示上次轉檔錯誤（rerun 後仍可見）
            if st.session_state.get("stt_error"):
                st.error(f"❌ 轉檔流程錯誤：{st.session_state.stt_error}")
                st.session_state.stt_error = None

            def disable_stt_btn():
                st.session_state.stt_btn_disabled = True

            # 若主檔名清單 + 切軌模式完全一致->沿用舊逐字稿
            step1_confirmed = st.session_state.get("step1_success") or st.session_state.get("step1_success_clone")
            if st.button("開始轉檔", key="start_stt", disabled=st.session_state.stt_btn_disabled or not step1_confirmed, on_click=disable_stt_btn):
                
                # 條件符合：沿用舊逐字稿
                print(f"current_names:{current_names} vs reuse_main_names:{reuse_main_names}")
                print(f"current_user_split:{user_split} vs original_user_split:{original_user_split}")
                print(f"reuse_data.get(逐字稿路徑清單):{reuse_data.get('逐字稿路徑清單')}")            
                _skip_reuse = st.session_state.get("is_clone") and st.session_state.get("step1_success_clone")
                if not _skip_reuse and (current_names == reuse_main_names) and (user_split == original_user_split) and reuse_data.get('逐字稿路徑清單'):
                    old_transcripts = reuse_data.get('逐字稿路徑清單', [])
                    dest_paths = []

                    for src in old_transcripts:
                        if not src:
                            continue
                        
                        # 智能路徑解析：處理舊專案（根目錄）和新專案（子資料夾）
                        actual_src = None

                        if USE_GCS:
                            from app.utils.gcs import exists as _gcs_exists
                            if _gcs_exists(src):
                                actual_src = src
                        else:
                            # 1. 嘗試使用原始路徑
                            if os.path.isfile(src):
                                actual_src = src
                            else:
                                # 2. 如果原始路徑不存在，嘗試在逐字稿子資料夾中尋找
                                src_parts = src.split(os.sep)
                                if 'logs' in src_parts:
                                    logs_idx = src_parts.index('logs')
                                    if logs_idx + 1 < len(src_parts):
                                        old_project_folder = os.sep.join(src_parts[:logs_idx+2])
                                        filename = os.path.basename(src)
                                        alt_src = os.path.join(old_project_folder, "逐字稿", filename)
                                        if os.path.isfile(alt_src):
                                            actual_src = alt_src
                        
                        # 如果找到檔案，複製到新專案
                        if actual_src:
                            dst = path_join(transcript_folder, actual_src.split("/")[-1].split("\\")[-1])
                            try:
                                if USE_GCS:
                                    from app.utils.gcs import read_bytes as _rb, write_bytes as _wb
                                    _wb(dst, _rb(actual_src))
                                else:
                                    shutil.copy2(actual_src, dst)
                                dest_paths.append(dst)
                                print(f"✅ 成功複製逐字稿：{actual_src} -> {dst}")
                            except Exception as e:
                                st.warning(f"⚠️ 無法複製逐字稿：{actual_src} -> {e}")
                        else:
                            print(f"⚠️ 找不到逐字稿檔案：{src}")

                    if dest_paths:
                        #  更新 Session（統一用複數，並保留單數相容）
                        st.session_state.stt_done = True
                        st.session_state.transcript_paths = dest_paths  # 存成 list

                        #  寫入 meta.json（存放在專案根目錄）
                        try:
                            _update_meta_field(project_folder,
                                use_speaker_split=bool(user_split),
                                transcript_source="reuse",
                                transcript_files=[p.split("/")[-1].split("\\")[-1] for p in dest_paths])
                        except Exception as e:
                            st.warning(f"⚠️ 無法寫入 meta.json：{e}")

                        # 複製音檔（讓 clone 模式也能回播）
                        old_audio_paths = reuse_data.get("音檔路徑清單", [])
                        copied_audio_paths = []
                        for _asrc in old_audio_paths:
                            if not _asrc:
                                continue
                            _afname = _asrc.split("/")[-1].split("\\")[-1]
                            _adst = path_join(project_folder, _afname)
                            try:
                                if USE_GCS:
                                    gcs_write_bytes(_adst, gcs_read_bytes(_asrc))
                                else:
                                    shutil.copy2(_asrc, _adst)
                                copied_audio_paths.append(_adst)
                            except Exception as _ae:
                                st.warning(f"⚠️ 無法複製音檔：{_afname} → {_ae}")

                        if copied_audio_paths:
                            st.session_state.audio_file_paths = copied_audio_paths
                            st.session_state.audio_file_names = [p.split("/")[-1].split("\\")[-1] for p in copied_audio_paths]
                            try:
                                _update_meta_field(project_folder, audio_paths=copied_audio_paths)
                            except Exception as _me:
                                st.warning(f"⚠️ 無法寫入音檔 meta：{_me}")
                            append_log(st.session_state.acceptance_id, f"沿用音檔完成，共複製 {len(copied_audio_paths)} 個檔案至 {project_folder}")

                        # 寫入log
                        append_log(st.session_state.acceptance_id, f"沿用逐字稿：{src} -> {dst}")
                        append_log(st.session_state.acceptance_id, f"沿用逐字稿完成，共複製 {len(dest_paths)} 個檔案至 {transcript_folder}")
                        copied_list = "  \n".join(["• " + p.split("/")[-1].split("\\")[-1] for p in dest_paths])
                        audio_copied_msg = f"，音檔已複製 {len(copied_audio_paths)} 個" if copied_audio_paths else ""
                        st.success(f"📝 沿用原逐字稿{audio_copied_msg}，已複製到新專案：  \n{copied_list}")
                        st.session_state.stt_btn_disabled = False
                        st.rerun()
                    else:
                        st.warning("⚠️ 找到條件相符，但舊專案中沒有可複製的逐字稿檔案。")
                        st.session_state.stt_btn_disabled = False
                        st.rerun()

                #重轉逐字稿
                else:
                    if st.session_state.stt_done:
                        # 逐字稿已從 clone Step 0 複製完成，直接刷新顯示
                        st.session_state.stt_btn_disabled = False
                        st.rerun()
                    elif not st.session_state.stt_done:
                        # 1) 用已落地檔案路徑
                        disk_paths = st.session_state.get("audio_file_paths", [])
                        if not disk_paths:
                            st.error("找不到要上傳的音檔路徑，請回到 Step 1 重新確認。")
                            st.stop()

                        input_folder = st.session_state.audio_folder  # 直接用 Step1 落地資料夾

                        # 🔍 查詢 GPU 佇列狀態，顯示詳細排隊資訊
                        from app.audio.transcribe import is_lock_busy, get_jobs_ahead
                        import uuid as _uuid

                        # 產生本次任務的唯一 ID，傳給 transcribe_folder 讓它加入佇列
                        _my_job_id = str(_uuid.uuid4())

                        _gpu_busy = is_lock_busy()

                        # ── 取得目前佇列中排在我前面的任務 (僅在 GPU 忙碌時) ──
                        _queue_ahead = get_jobs_ahead(_my_job_id) if _gpu_busy else []

                        # ── 取得我自己的音檔清單與時長 ──
                        # 若有 split，只有真正雙聲道的音檔才展開 left + right
                        _my_file_paths = st.session_state.get("audio_file_paths", [])
                        _my_files = []
                        for _p in _my_file_paths:
                            _fname = _p.split("/")[-1].split("\\")[-1]
                            _base, _ext = os.path.splitext(_fname)
                            _dur = 0.0
                            _is_stereo = False
                            try:
                                from pydub import AudioSegment as _AS
                                _b = gcs_read_bytes(_p) if USE_GCS else open(_p, "rb").read()
                                _seg = _AS.from_file(BytesIO(_b), format=_ext.lower().lstrip("."))
                                _dur = len(_seg) / 1000.0
                                _is_stereo = _seg.channels == 2
                            except Exception:
                                pass
                            _my_files.append({"name": _fname, "duration_sec": _dur})
                            if user_split and _is_stereo:
                                # 雙聲道才有 left + right
                                _my_files.append({"name": f"{_base}_left{_ext}",  "duration_sec": _dur})
                                _my_files.append({"name": f"{_base}_right{_ext}", "duration_sec": _dur})

                        # ── 計算總時長 ──
                        _queue_total_sec = sum(
                            fi["duration_sec"]
                            for job in _queue_ahead for fi in job["files"]
                        )
                        _my_total_sec = sum(f["duration_sec"] for f in _my_files)
                        _grand_total_sec = _queue_total_sec + _my_total_sec
                        _estimated_sec = _grand_total_sec / 6

                        # ── 顯示資訊卡片 ──
                        _row = 1
                        if _gpu_busy:
                            st.warning("⏳ GPU 忙碌中，您已進入排隊...")

                        _split_note = "（已展開原檔 + left + right）" if user_split else ""
                        st.markdown(f"##### 📁 待轉檔明細：")
                        for _i, _fi in enumerate(_my_files, _row):
                            st.markdown(
                                f"<div style='display: flex; align-items: center; white-space: nowrap; overflow: hidden; margin-bottom: 4px;'>"
                                f"<span style='font-weight: bold; margin-right: 8px;'>&nbsp;&nbsp;{_i}.</span> "
                                f"<span style='color: #198754; background-color: #f8f9fa; padding: 2px 6px; border-radius: 4px; overflow: hidden; text-overflow: ellipsis; max-width: 70%; display: inline-block;'>{_fi['name']}</span> "
                                f"<span style='margin-left: 8px;'>｜&nbsp; {format_duration(_fi['duration_sec'])}</span>"
                                f"</div>",
                                unsafe_allow_html=True
                            )
                        st.markdown("---")

                        _queue_note = (
                            f"（待轉檔明細 {format_duration(_my_total_sec)} + 前方排隊 {format_duration(_queue_total_sec)}）"
                            if _gpu_busy and _queue_total_sec > 0 else ""
                        )
                        st.info(
                            f"📊 **總計音檔長度：{format_duration(_grand_total_sec)}**{_queue_note}　　"
                            f"⏱️ **預估轉錄時間：約 {format_duration(_estimated_sec)}**"
                        )

                        _stt_status_box = st.empty()
                        # _stt_status_box.info("轉錄完成後才可開始 AI 質檢；若 GPU VRAM 不足，系統會先排隊等待釋放。")

                        with st.spinner("🎙️ 正在使用 Whisper 地端服務轉文字，請稍候..."):
                            try:
                                from app.audio.transcribe import transcribe_folder_fifo

                                def _stt_status_update(status):
                                    state = status.get("state", "")
                                    fname    = status.get("file") or status.get("current_file") or "音檔"
                                    progress = status.get("progress", "")
                                    if state in ("transcribing", "running"):
                                        _stt_status_box.info(f"正在轉錄 {fname}（{progress}）")
                                    elif state == "queued":
                                        _stt_status_box.info(f"排隊等待中…（{progress}）")

                                saved_paths = transcribe_folder_fifo(
                                    input_folder=input_folder,
                                    output_dir=transcript_folder,
                                    job_id=_my_job_id,
                                    status_callback=_stt_status_update,
                                    user_split=user_split,
                                )

                                saved_names = [p.split("/")[-1].split("\\")[-1] for p in saved_paths]

                                # 成功才更新 Session（統一使用複數 + 保留單數相容）
                                if saved_paths:
                                    st.session_state.stt_done = True
                                    st.session_state.transcript_paths = saved_paths

                                    # 寫入 meta.json（存放在專案根目錄）
                                    try:
                                        _update_meta_field(project_folder,
                                            use_speaker_split=bool(user_split),
                                            transcript_source="local",
                                            transcript_files=saved_names)
                                    except Exception as e:
                                        st.warning(f"⚠️ 無法寫入 meta.json：{e}")
                                    # 寫入 log
                                    append_log(st.session_state.acceptance_id, f"GPU 轉文字完成，共儲存 {len(saved_paths)} 個音檔/逐字稿至 {transcript_folder}")
                                    stt_list = "  \n".join(["• " + p.split("/")[-1].split("\\")[-1] for p in saved_paths])
                                    st.success(f"📝 轉檔完成，儲存 {len(saved_paths)} 個檔案  \n{stt_list}")
                                    st.session_state.stt_btn_disabled = False
                                    st.rerun()
                                else:
                                    st.warning("⚠️ 這次沒有產生任何新的逐字稿或切軌檔。")
                                    st.session_state.stt_btn_disabled = False
                                    st.rerun()
                            except Exception as e:
                                st.session_state.stt_error = str(e)
                                st.session_state.stt_btn_disabled = False
                                st.rerun()



            if st.session_state.stt_done:
                st.markdown('<p style="font-size: 24px; font-weight: bold;">下載逐字稿</p>', unsafe_allow_html=True)
                _tp = st.session_state.get("transcript_paths", [])
                if _tp:
                    def _file_time(p):
                        try:
                            ts = os.path.getmtime(p)
                            return _dt.datetime.fromtimestamp(ts, tz=_TW_TZ).strftime("%Y/%m/%d %H:%M:%S")
                        except Exception:
                            return _now_tw().strftime("%Y/%m/%d %H:%M:%S")
                    _tp_rows = [{
                        "逐字稿路徑": local_path_to_download_button(p),
                        "轉檔時間": _file_time(p)
                    } for p in _tp if p.endswith(".txt")]
                    _tp_html = (
                        "<style>table th { text-align: center !important; }</style>"
                        + pd.DataFrame(_tp_rows).to_html(escape=False, index=True)
                    )
                    st.markdown(_tp_html, unsafe_allow_html=True)
                st.info("✅ 逐字稿已完成，請切換到「比對關鍵字」或「AI 質檢」繼續操作")

        # ========== 共用：音檔回播 helper（比對關鍵字 & AI 質檢共用）==========
        def _get_audio_path(transcript_path: str) -> str:
            """從逐字稿路徑推導原始音檔路徑（GCS / 本機通用）"""
            import re
            fname = os.path.basename(transcript_path)
            from app.utils.media_reconcile import transcript_stem_to_audio_id as _ts2aid
            base = _ts2aid(os.path.splitext(fname)[0])
            audio_dir = os.path.dirname(os.path.dirname(transcript_path))
            for ext in (".wav", ".mp3", ".mp4", ".m4a", ".mpeg4"):
                if USE_GCS:
                    candidate = path_join(audio_dir, base + ext)
                    if gcs_exists(candidate):
                        return candidate
                else:
                    candidate = os.path.join(audio_dir, base + ext)
                    if os.path.exists(candidate):
                        return candidate
            return ""

        _audio_cache: dict = {}  # 同一音檔只載入一次（整個 session 共用）

        # C: clip HTML 快取 — key=(audio_path, start_ms, end_ms)，翻頁回來不重算
        if "_clip_html_cache" not in st.session_state:
            st.session_state["_clip_html_cache"] = {}
        _clip_html_cache: dict = st.session_state["_clip_html_cache"]

        def _audio_clip_player(transcript_path: str, timestamp_str: str) -> str:
            """截取逐字稿時間戳對應的音訊片段，回傳 HTML <audio> 播放器字串"""
            import re, base64
            from io import BytesIO
            from pydub import AudioSegment

            # ── 設定 vendor ffmpeg/ffprobe 確保 pydub 正常運作 ──
            _v_ffmpeg_bin = _os.path.join(BASE_DIR, "vendor", "ffmpeg-master-latest-win64-gpl", "bin")
            _v_ffmpeg = _os.path.join(_v_ffmpeg_bin, "ffmpeg.exe")
            _v_ffprobe = _os.path.join(_v_ffmpeg_bin, "ffprobe.exe")
            if _os.path.isfile(_v_ffmpeg):
                AudioSegment.converter = _v_ffmpeg
                AudioSegment.ffprobe = _v_ffprobe

            audio_path = _get_audio_path(transcript_path)
            if not audio_path:
                return "—"

            m = re.search(r'\[(\d+:\d+:\d+\.\d+)\s*--\s*(\d+:\d+:\d+\.\d+)\]', timestamp_str)
            if not m:
                return "—"

            def to_ms(t):
                h, mi, s = t.split(":")
                return int(h) * 3600000 + int(mi) * 60000 + round(float(s) * 1000)

            start_ms, end_ms = to_ms(m.group(1)), to_ms(m.group(2))

            # C: 命中快取直接回傳，跳過裁切+編碼
            _cache_key = (audio_path, start_ms, end_ms)
            if _cache_key in _clip_html_cache:
                return _clip_html_cache[_cache_key]

            if audio_path not in _audio_cache:
                if USE_GCS:
                    ext = os.path.splitext(audio_path)[1].lower().lstrip(".")
                    _audio_cache[audio_path] = AudioSegment.from_file(BytesIO(gcs_read_bytes(audio_path)), format=ext)
                else:
                    ext = os.path.splitext(audio_path)[1].lower().lstrip(".")
                    _audio_cache[audio_path] = AudioSegment.from_file(audio_path, format=ext)
            audio = _audio_cache[audio_path]

            # A: 降為 8kHz mono + 16k bitrate（電話錄音品質足夠，編碼速度約快 2x）
            clip = audio[start_ms:end_ms].set_channels(1).set_frame_rate(8000)
            buf = BytesIO()
            clip.export(buf, format="mp3", bitrate="16k")
            b64 = base64.b64encode(buf.getvalue()).decode()
            html = (
                f'<audio src="data:audio/mp3;base64,{b64}" '
                f'controls style="height:28px;width:100%;min-width:160px;display:block">'
                f'</audio>'
            )
            # C: 寫入快取
            _clip_html_cache[_cache_key] = html
            return html

        # ========== 共用：分頁列 helper ==========
        def _render_pagination(total: int, page_key: str, size_key: str,
                               size_options=None, btn_suffix: str = "") -> tuple:
            """
            共用分頁列：[每頁▼][上一頁][共N筆，第N/N頁][下一頁]
            回傳 (start, end) 供外部切 slice。
            """
            if size_options is None:
                size_options = [10, 20, 30, 50]

            _page_size = st.session_state.get(size_key, size_options[0])
            if _page_size not in size_options:
                _page_size = size_options[0]

            _total_pages = max(1, (total + _page_size - 1) // _page_size)
            _page = max(0, min(st.session_state.get(page_key, 0), _total_pages - 1))
            st.session_state[page_key] = _page   # 修正越界

            _c_ps, _c_prev, _c_mid, _c_next = st.columns([0.5, 1, 3, 1])
            with _c_ps:
                _new_size = st.selectbox(
                    "每頁筆數", size_options,
                    index=size_options.index(_page_size),
                    key=f"pg_size_{btn_suffix}",
                    label_visibility="collapsed",
                )
                if _new_size != _page_size:
                    st.session_state[size_key] = _new_size
                    st.session_state[page_key] = 0
                    st.rerun()
            with _c_prev:
                if st.button("上一頁", disabled=_page == 0,
                             use_container_width=True, key=f"pg_prev_{btn_suffix}"):
                    st.session_state[page_key] = _page - 1
                    st.rerun()
            with _c_mid:
                st.markdown(
                    f"<div style='text-align:center;padding-top:8px;'>"
                    f"共 <b>{total}</b> 筆，第 <b>{_page+1}</b> / <b>{_total_pages}</b> 頁"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with _c_next:
                if st.button("下一頁", disabled=_page >= _total_pages - 1,
                             use_container_width=True, key=f"pg_next_{btn_suffix}"):
                    st.session_state[page_key] = _page + 1
                    st.rerun()

            _start = _page * _page_size
            return _start, _start + _page_size

        # ========== 頁籤介面：關鍵字比對 & AI 質檢 ==========
        st.markdown("<br><br><br><br>", unsafe_allow_html=True)
        st.markdown("""
        <style>
        /* ── 頁籤整體列：加紅色頂部橫條 ── */
        .stTabs [data-baseweb="tab-list"] {
            border-bottom: 3px solid #cc0000;
            gap: 64px;
        }

        /* ── 所有頁籤按鈕基本樣式 ── */
        .stTabs [data-baseweb="tab-list"] button {
            font-size: 36px;
            font-weight: bold;
            padding: 10px 48px;
            height: auto !important;
            min-height: 64px;
            line-height: 1.3;
            border-radius: 8px 8px 0 0;
            background-color: #f0f0f0;
            color: #555555;
            border: 1px solid #ddd;
            border-bottom: none;
            transition: background-color 0.2s ease, color 0.2s ease;
        }

        /* ── 頁籤按鈕文字 ── */
        .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
            font-size: 36px;
            font-weight: bold;
        }

        /* ── hover 效果：滑鼠移近時變淡紅 ── */
        .stTabs [data-baseweb="tab-list"] button:hover {
            background-color: #ffecec;
            color: #cc0000;
        }

        /* ── 選中的頁籤：整個紅色背景、白色文字 ── */
        .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
            background-color: #cc0000 !important;
            color: #ffffff !important;
            border-color: #cc0000 !important;
            box-shadow: 0 -2px 6px rgba(204,0,0,0.3);
        }

        /* ── 選中頁籤的文字也變白 ── */
        .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] [data-testid="stMarkdownContainer"] p {
            color: #ffffff !important;
            font-size: 36px;
            font-weight: bold;
        }

        /* ── 移除 Streamlit 預設的藍色底線 ── */
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: transparent !important;
        }
        </style>
        """, unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["比對關鍵字", "AI 質檢"])

        # ==================== 頁籤一：關鍵字比對 ====================
        with tab1:
            st.markdown('<p style="font-size: 36px; font-weight: bold;">上傳「關鍵字」</p>', unsafe_allow_html=True)
            
            # ── 防呆輔助函式 ──
            def _validate_keywords(f):
                """回傳 (ok: bool, msg: str)"""
                try:
                    import openpyxl as _xl
                    if f.name.endswith(".xlsx"):
                        wb = _xl.load_workbook(f, read_only=True)
                        f.seek(0)
                        sheets = [s.strip() for s in wb.sheetnames]
                        missing = [s for s in ["必有", "禁止"] if s not in sheets]
                        if missing:
                            return False, f"❌ **格式錯誤**：缺少工作表 `{'`, `'.join(missing)}`，請確認上傳的是 keywords，而非 audioitem 或 questionset"
                        return True, f"✅ 格式正確（含 `必有` / `禁止` 工作表）"
                    else:
                        return False, "❌ **格式錯誤**：關鍵字必須包含多個工作表（必有/禁止），請上傳 Excel (.xlsx) 格式，不支援 CSV。"
                except Exception as e:
                    return False, f"❌ 讀取失敗：{e}"
            
            # # ========== DEBUG 訊息 ==========
            # with st.expander("🐛 Debug 訊息（點擊展開）"):
            #     st.write("**Session State 檢查：**")
            #     st.write(f"- acceptance_id: {st.session_state.get('acceptance_id', '❌ 未設定')}")
            #     st.write(f"- is_clone: {st.session_state.get('is_clone', '❌ 未設定')}")
            #     st.write(f"- stt_done: {st.session_state.get('stt_done', '❌ 未設定')}")
            #     st.write(f"- log_keywords_path: {st.session_state.get('log_keywords_path', '❌ 未設定')}")
            #     st.write("\n**所有 Session State 變數：**")
            #     st.json({k: str(v)[:100] for k, v in st.session_state.items()})
            
            # ========== Step 3: 自訂關鍵字上傳 ==========
            # Clone 模式
            if st.session_state["is_clone"]:
                # 1. file_uploader 顯示上傳區
                # st.info("🟢 **關鍵字檔案 `keywords`**　｜　必要工作表：`必有`、`禁止`", icon="ℹ️")
                _kw_sample_path = os.path.join(BASE_DIR, "templates", "keywords_sample.xlsx")
                _kw_text = "點擊下載範例"
                try:
                    with open(_kw_sample_path, "rb") as _f:
                        _b64 = base64.b64encode(_f.read()).decode()
                    _kw_icon = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{_b64}" download="keywords_sample.xlsx" title="下載範例檔" style="text-decoration: none;"><img src="https://cdn-icons-png.flaticon.com/512/732/732220.png" width="24" style="vertical-align: middle; margin-left: 10px;"></a>'
                except FileNotFoundError:
                    _kw_icon = '<span style="color:red; font-size:18px; margin-left:10px;">(未找到範例檔)</span>'
                st.markdown(f'<span style="font-size: 18px;">關鍵字：{_kw_icon} {_kw_text}</span>', unsafe_allow_html=True)
                uploaded_keywords = st.file_uploader(
                    _kw_text,
                    type=["xlsx"],
                    accept_multiple_files=True,  # 關鍵字只能上傳一個
                    label_visibility="collapsed",
                    key="keyword_uploader_clone")
                
                if uploaded_keywords:
                    for kw_file in uploaded_keywords:
                        _ok, _msg = _validate_keywords(kw_file)
                        if _ok:
                            st.success(f"{kw_file.name}: {_msg}")
                        else:
                            st.error(f"{kw_file.name}: {_msg}")

                # 2. 每次進入 Step3（Clone）都從 reuse_data 載入歷史關鍵字
                reuse_data = st.session_state.get("reuse_project_data", {})
                current_reuse_key = reuse_data.get("原始受理編號")

                # 3. 初始化 clone 模式的檔案物件
                # ③ 兩種情況要做初始化：
                #    A. 尚未初始化過（clone_kw_initialized旗標為 False）
                #    B. 上次初始化的對象不是這個專案（換了另一個「原始受理編號」）
                if (not st.session_state.get("clone_kw_initialized", False)) or \
                   (st.session_state.get("clone_kw_initialized_for") !=  current_reuse_key):
                    
                    st.session_state.clone_keyword_files = []
                    reuse_kw_raw = reuse_data.get("關鍵字路徑")
                    print(f"reuse_kw_raw:{reuse_kw_raw}") #可能是檔案路徑或 data URI / <a> 形式
                    st.session_state.clone_keyword_files = parse_reuse_keywords_to_fileobjs(reuse_kw_raw) #將「檔案路徑」或「data URI / <a>」轉成obj
                    print(f"st.session_state.clone_keyword_files:{st.session_state.clone_keyword_files}")
                    st.session_state.clone_kw_initialized = True #打上「已初始化」旗標，避免每次 rerun 都重載（這樣使用者按了❌刪除才會保留效果）
                    st.session_state.clone_kw_initialized_for = current_reuse_key #記錄這次初始化是針對哪一個「原始受理編號」

                    st.session_state.remove_clone_kw_indices = set() # 暫存使用者按❌想刪除的索引
                    st.session_state.run_remove_clone_kw = False # 旗標：下一輪 rerun 才真正執行刪除

                # 若上一輪按了任何 ❌，這輪先真正刪掉
                if st.session_state.run_remove_clone_kw:
                    to_remove = set(st.session_state.remove_clone_kw_indices)
                    # 重新過濾：只保留沒有被標記的檔案
                    st.session_state.clone_keyword_files = [ 
                        obj for i, obj in enumerate(st.session_state.clone_keyword_files)
                        if i not in to_remove
                    ]
                    st.session_state.remove_clone_kw_indices.clear()                                   # 清空待刪名單
                    st.session_state.run_remove_clone_kw = False                                      # 清旗標

                # (6) 顯示 clone 關鍵字清單（每一個都有 ❌ 可刪）
                st.markdown("🔁 載入歷史關鍵字：")
                if st.session_state.clone_keyword_files:
                    for idx, f in enumerate(st.session_state.clone_keyword_files):
                        c1, c2 = st.columns([8, 1])
                        with c1:
                            size_kb = len(f.getbuffer()) / 1024
                            st.markdown(f"📄 **{getattr(f, 'name', 'keywords.xlsx')}** ({size_kb:.1f} KB)")
                        with c2:
                            # 用唯一 key，避免與別的按鈕衝突
                            if st.button("❌", key=f"remove_clone_kw_{idx}"):
                                st.session_state.remove_clone_kw_indices.add(idx)
                                st.session_state.run_remove_clone_kw = True
                                st.rerun()  # 立即刷新 UI

                # (7) 確認按鈕：合併 cloned + uploaded，最後**必須只有 1 份**
                if st.button("確定使用關鍵字"):
                    # (7-1) 合併候選
                    merged = []
                    # 先放 cloned（可能 0~多個）
                    if st.session_state.clone_keyword_files:
                        merged.extend(st.session_state.clone_keyword_files)
                    # 再放上傳的（可能 0~多個）
                    if uploaded_keywords:
                        merged.extend(uploaded_keywords)
                    final_files = dedup_by_name(merged)
                    print(f"final_kw: {final_files}")

                    # (7-3) 驗證只能 1 份
                    if len(final_files) > 1:
                        st.warning("❗ 只能保留**一份**關鍵字檔案，請刪除或取消多餘的檔案後再確認。")
                    elif len(final_files) == 0:
                        st.warning("請上傳一份關鍵字檔案。")
                    else:
                        # (7-4) 落地唯一檔案
                        (file_obj,) = final_files  # 序列解包，同 final_files[0]
                        log_folder_path = init_project_log_folder(st.session_state.acceptance_id)
                        dst = path_join(log_folder_path, getattr(file_obj, "name", "keywords.xlsx"))
                        if hasattr(file_obj, "seek"):
                            file_obj.seek(0)
                        write_and_protect(dst, file_obj.read())

                        # (7-5) 更新 session（統一命名）
                        st.session_state.log_keywords_path = dst
                        st.session_state.uploaded_keywords = file_obj
                        if USE_GCS:
                            from io import BytesIO
                            st.session_state["keywords_dict"] = exceltodict(BytesIO(gcs_read_bytes(dst)))
                        else:
                            st.session_state["keywords_dict"] = exceltodict(dst)

                        # (7-6) 寫 log
                        append_log(st.session_state.acceptance_id, f"上傳關鍵字：{dst}")

                        # (7-7) 寫 meta（若你已有工具函式）
                        _update_meta_field(log_folder_path, keyword_path=st.session_state.log_keywords_path)

                        # (7-8) 成功訊息
                        _dst_name = dst.split("/")[-1].split("\\")[-1]
                        st.success(f"✅ 已上傳關鍵字：{_dst_name}")

            # ========== Step 3 非 Clone ==========
            else:  # not is_clone
                # 1. 顯示上傳器
                # st.info("🟢 **關鍵字檔案 `keywords`**　｜　必要工作表：`必有`、`禁止`", icon="ℹ️")
                _kw_sample_path = os.path.join(BASE_DIR, "templates", "keywords_sample.xlsx")
                _kw_text = "點擊下載範例"
                try:
                    with open(_kw_sample_path, "rb") as _f:
                        _b64 = base64.b64encode(_f.read()).decode()
                    _kw_icon = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{_b64}" download="keywords_sample.xlsx" title="下載範例檔" style="text-decoration: none;"><img src="https://cdn-icons-png.flaticon.com/512/732/732220.png" width="24" style="vertical-align: middle; margin-left: 10px;"></a>'
                except FileNotFoundError:
                    _kw_icon = '<span style="color:red; font-size:18px; margin-left:10px;">(未找到範例檔)</span>'
                st.markdown(f'<span style="font-size: 18px;">關鍵字：{_kw_icon} {_kw_text}</span>', unsafe_allow_html=True)
                uploaded_keywords = st.file_uploader(
                    _kw_text,
                    type=["xlsx"],
                    key="keyword_uploader_new",
                    label_visibility="collapsed",
                    accept_multiple_files=False)  # 明確宣告單檔
                
                if uploaded_keywords:
                    _ok, _msg = _validate_keywords(uploaded_keywords)
                    if _ok:
                        st.success(_msg)
                    else:
                        st.error(_msg)
                
                # 2. 確認使用
                if st.button("確定使用關鍵字檔"):
                    if uploaded_keywords is None:
                        st.warning("請上傳一份關鍵字檔案。")
                    else:
                        # 3. 寫入專案資料夾
                        log_folder_path = init_project_log_folder(st.session_state.acceptance_id)
                        filename = getattr(uploaded_keywords, "name", "keywords.xlsx")
                        log_keywords_path = path_join(log_folder_path, filename)
                        write_and_protect(log_keywords_path, uploaded_keywords.read())

                        # 4. 更新 session
                        st.session_state.uploaded_keywords = uploaded_keywords
                        st.session_state.log_keywords_path = log_keywords_path

                        # 5.解析成字典
                        if USE_GCS:
                            from io import BytesIO
                            _kw_io = BytesIO(gcs_read_bytes(log_keywords_path))
                            st.session_state["keywords_dict"] = exceltodict(_kw_io)
                        else:
                            st.session_state["keywords_dict"] = exceltodict(log_keywords_path)

                        # 5. 寫入 log
                        append_log(st.session_state.acceptance_id, f"上傳關鍵字：{log_keywords_path}")

                        # 6. 寫入 meta
                        _update_meta_field(log_folder_path, keyword_path=st.session_state.log_keywords_path)
                        
                        # 7. 成功訊息，並清除舊結果
                        st.success(f"✅ 已上傳關鍵字：{uploaded_keywords.name}")
                        for k in ["show_results", "log_result_path"]:
                            st.session_state.pop(k, None)        

            # ========== Step 4: 比對結果彙整 ==========
            st.markdown('----------------------------------')
            st.markdown('<p style="font-size: 36px; font-weight: bold;">彙整比對結果</p>', unsafe_allow_html=True)

            
            # 初始化查詢觸發 flag
            if "df_results_query_triggered" not in st.session_state:
                st.session_state.df_results_query_triggered = False
            if "last_df_filters" not in st.session_state:
                st.session_state.last_df_filters = {
                    "chars": [],
                    "sources": [],
                    "keywords": [],
                    "matches": [],
                    "paths": []
                }
            if "filter_page" not in st.session_state:
                st.session_state.filter_page = 0
            if "filter_page_size" not in st.session_state:
                st.session_state.filter_page_size = 50
            if "show_filter" not in st.session_state:
                st.session_state.show_filter = False
            if "df_results_filter_confirmed" not in st.session_state:
                st.session_state.df_results_filter_confirmed = False

            # 檢查是否已完成前置步驟
            transcript_paths = st.session_state.get("transcript_paths", [])
            keywords_path = st.session_state.get("log_keywords_path", None)
            
            # 顯示前置步驟完成狀態
            if not transcript_paths:
                st.warning("⚠️ 請先完成 Step 1/Step 2 取得逐字稿")
            
            if not keywords_path:
                st.warning("⚠️ 請先上傳關鍵字")
            
            # 設定 transcript_path 和 keyword_path
            print(f"transcript_paths:{transcript_paths}")
            print(f"keywords_path:{keywords_path}")

            if "kw_btn_disabled" not in st.session_state:
                st.session_state.kw_btn_disabled = False
            # 切換 tab 再回來：若上次比對已完成，自動解鎖讓使用者可以重新執行
            elif st.session_state.get("show_results", False):
                st.session_state.kw_btn_disabled = False

            if keywords_path and transcript_paths:
                btn_clicked = st.button("執行比對", disabled=st.session_state.kw_btn_disabled)
            else:
                btn_clicked = False

            if btn_clicked:
                st.session_state.kw_btn_disabled = True

                try:
                    with st.spinner("正在比對中..."):
                        _unit = st.session_state.get("unit_code", "3")
                        # 有聲道的單位（服中/智客）跑三個 role，讓 Excel 和篩選器包含所有逐字稿
                        # 直效無聲道，只跑「不分」即可（已涵蓋所有 topic）
                        _roles = ["不分", "客服", "客戶"] if _unit in CHANNEL_MAP else ["不分"]
                        _dfs = []
                        for _role in _roles:
                            _df = run_callcompliance(
                                transcript_paths, keywords_path, debug=True,
                                keywords_dict=st.session_state.get("keywords_dict"),
                                role=_role,
                                unit=_unit,
                                channel_map=CHANNEL_MAP,
                            )
                            _dfs.append(_df)
                        df_results = pd.concat(_dfs, ignore_index=True) if _dfs else pd.DataFrame(
                            columns=["來源", "角色", "關鍵字", "逐字稿名稱", "比對行數", "逐字稿時間", "檔案", "是否比對到"]
                        )
                    print(df_results)
                    #轉為字串並處理空值欄位
                    df_results = df_results.fillna("").astype(str)
                    st.session_state["df_results"] = df_results  # 存到 session_state
                    st.session_state.df_results_query_triggered = False  # 預設不立刻顯示查詢結果

                    # 匯出檔名 & 儲存路徑（雲地通用）
                    export_filename = f"比對結果_{_now_tw():%Y%m%d_%H%M%S}.xlsx"
                    log_folder_path = init_project_log_folder(st.session_state.acceptance_id)
                    export_path = path_join(log_folder_path, export_filename)

                    # 顯示提示訊息
                    st.session_state["success_msg"] = f"比對完成，已儲存至比對結果路徑"
                    st.session_state["df_results_info"] = pd.DataFrame([{
                        "結果路徑": export_path,
                        "比對時間": _now_tw().strftime("%Y/%m/%d %H:%M:%S")
                    }])
                    st.session_state["show_results"] = True  # 額外記錄「比對完成」
                    # 直接存入 project_logs 資料夾，不寫入 result
                    excel_bytes = io.BytesIO() #建立記憶體中暫存區
                    df_results.to_excel(excel_bytes, index=False) #寫入暫存區
                    write_and_protect(export_path, excel_bytes.getvalue()) #取出暫存區中Excel
                    append_log(st.session_state.acceptance_id, f"比對完成：{export_path}")
                    st.session_state.log_result_path = export_path

                    # 路徑標準化（全都 list）
                    norm_transcript_paths = _norm_paths(st.session_state.transcript_paths)
                    norm_log_keywords_path = _norm_paths(st.session_state.log_keywords_path)
                    norm_log_result_path = _norm_paths(st.session_state.log_result_path)

                    # 加入歷史紀錄
                    st.session_state.history = st.session_state.get("history", [])
                    st.session_state.history.append({
                        "受理編號": st.session_state.acceptance_id,
                        "員工編號":st.session_state.employee_id,
                        "逐字稿路徑清單": norm_transcript_paths, #list 檔案路徑清單
                        "關鍵字路徑": norm_log_keywords_path, #str 檔案路徑
                        "比對結果路徑": norm_log_result_path #str 檔案路徑
                    })

                    st.session_state.kw_btn_disabled = False
                    st.rerun()
                except Exception as _kw_err:
                    st.session_state.kw_btn_disabled = False  # 重置，讓使用者可以重試
                    st.error(f"比對流程錯誤：{_kw_err}")
                
            # ➤ 「永遠顯示」比對成功訊息（只要有 show_results=True）
            if st.session_state.get("show_results", False):
                st.success(st.session_state.get("success_msg", ""))
            
            if st.session_state.get("show_results", False):
                st.markdown('<p style="font-size: 24px; font-weight: bold;">下載比對結果</p>', unsafe_allow_html=True)
                _df_ri = st.session_state.get("df_results_info", pd.DataFrame()).copy()
                if not _df_ri.empty and "結果路徑" in _df_ri.columns:
                    _df_ri["結果路徑"] = _df_ri["結果路徑"].apply(local_path_to_download_button)
                st.markdown("<style>table th{text-align:center!important}</style>" + _df_ri.to_html(escape=False, index=True), unsafe_allow_html=True)
            
                # # ➤ 立即下載 Excel（直接顯示下載鈕）
                # _result_path = st.session_state.get("log_result_path")
                # if _result_path and gcs_exists(_result_path):
                #     st.download_button(
                #         label="⬇️⬇️⬇️ 立即下載比對結果 Excel",
                #         data=gcs_read_bytes(_result_path),
                #         file_name=_result_path.replace("\\", "/").split("/")[-1],
                #         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                #     )


                # ✅ 顯示一個新按鈕，用來顯示篩選器
                if st.button("使用篩選器"):
                    st.session_state.show_filter = True

                #只有執行過篩選後，才進行下列動作
                if st.session_state.get("show_filter", False) and "df_results" in st.session_state:
                    df_results = st.session_state["df_results"]
                    st.markdown('<p style="font-size: 24px; margin-top: 30px; font-weight: bold;">篩選器</p>', unsafe_allow_html=True)

                    # ── 級聯篩選（Excel 行為：上層縮減下層選項）──
                    # 順序：角色(radio) → 逐字稿 → 來源 → 關鍵字 → 是否比對到
                    # 聲道對應：服中(1) 客服=_left/客戶=_right；智客(2) 客服=_right/客戶=_left；直效(3) 無聲道聯動

                    _unit = st.session_state.get("unit_code", "3")
                    _is_channel = _unit in CHANNEL_MAP  # 服中/智客有聲道；直效無

                    # 第1層：角色（radio，決定聲道方向）
                    # 直效無 _left/_right，客服/客戶選項無意義 → 只顯示「不分」並說明原因
                    if _is_channel:
                        role_choice = st.radio("角色", ["客服", "客戶", "不分"], horizontal=True, key="kw_role_radio")
                    else:
                        role_choice = "不分"
                        st.radio("角色", ["客服", "客戶", "不分"], index=2, horizontal=True,
                                 key="kw_role_radio", disabled=True,
                                 help="直效音檔不區分角色，客服／客戶無聲道分割，僅支援「不分」模式")
                        # st.caption("⚠️ 直效音檔不區分角色，客服／客戶選項不適用")
                    selected_chars = [] if role_choice == "不分" else [role_choice]

                    col0, col1, col2, col3 = st.columns(4)

                    # 第2層：逐字稿（客服/客戶依角色+聲道縮減；不分顯示完整逐字稿）
                    all_paths = sorted(df_results["逐字稿名稱"].dropna().unique())
                    if role_choice in ("客服", "客戶") and _unit in CHANNEL_MAP:
                        _ch = CHANNEL_MAP[_unit][role_choice]
                        path_options = [p for p in all_paths if _ch in p.lower()]
                    elif role_choice == "不分":
                        # 不分：只列出完整逐字稿（不含 _left/_right）
                        _all_suffixes = [s for ch in CHANNEL_MAP.values() for s in ch.values()]
                        path_options = [p for p in all_paths if not any(s in p.lower() for s in _all_suffixes)]
                    else:
                        path_options = all_paths
                    with col0:
                        _path_default = path_options
                        selected_paths = st.multiselect(
                            "角色對應的逐字稿",
                            options=path_options,
                            default=_path_default,
                            key=f"kw_transcript_{role_choice}_{_unit}",  # key 隨角色變 → 自動重設
                            format_func=lambda p: __import__('app.utils.media_reconcile', fromlist=['transcript_stem_to_audio_id']).transcript_stem_to_audio_id(os.path.splitext(p)[0]),
                        )

                    # 套用角色+逐字稿過濾
                    df_f0 = df_results.copy()
                    if selected_chars:
                        df_f0 = df_f0[df_f0["角色"].isin(selected_chars)]
                    if selected_paths:
                        df_f0 = df_f0[df_f0["逐字稿名稱"].isin(selected_paths)]
                    elif role_choice in ("客服", "客戶") and _unit in CHANNEL_MAP:
                        _ch = CHANNEL_MAP[_unit][role_choice]
                        df_f0 = df_f0[df_f0["逐字稿名稱"].str.lower().str.contains(_ch, na=False)]

                    # 第3層：來源（受角色+逐字稿過濾）
                    with col1:
                        selected_sources = st.multiselect("來源", sorted(df_f0["來源"].dropna().unique()))

                    # 第4層：關鍵字（受角色+逐字稿+來源過濾）
                    df_f1 = df_f0[df_f0["來源"].isin(selected_sources)] if selected_sources else df_f0
                    with col2:
                        selected_keywords = st.multiselect("上傳的關鍵字", sorted(df_f1["關鍵字"].dropna().unique()))

                    # 第5層：是否比對到（受全部前層過濾）
                    df_f2 = df_f1[df_f1["關鍵字"].isin(selected_keywords)] if selected_keywords else df_f1
                    with col3:
                        selected_matches = st.multiselect("是否比對到", sorted(df_f2["是否比對到"].dropna().unique()))

                    df_f4 = df_f2[df_f2["是否比對到"].isin(selected_matches)] if selected_matches else df_f2

                    # 在 multiselect 完成後檢查欄位是否變更
                    current_df_filters = {
                        "chars": selected_chars,
                        "sources": selected_sources,
                        "keywords": selected_keywords,
                        "matches": selected_matches,
                        "paths": selected_paths
                    }
                    if current_df_filters != st.session_state.last_df_filters:
                        st.session_state.df_results_query_triggered = False  # 一變就收起
                        st.session_state.filter_page = 0               # 重置到第一頁
                        st.session_state.last_df_filters = current_df_filters

                    # 確認查詢按鈕
                    if st.button("確認查詢"):
                        st.session_state.df_results_query_triggered = True
                        st.session_state.df_results_filter_confirmed = False  # 每次重新查詢 → 重置確認狀態

                    # 若按下確認查詢才顯示表格
                    if st.session_state.df_results_query_triggered:
                        #根據選擇的條件進行篩選
                        filtered_df = df_results.copy()
                        if selected_chars:  # 客服/客戶 按角色KW過濾；不分不過濾
                            filtered_df = filtered_df[filtered_df["角色"].isin(selected_chars)]
                        if selected_sources:
                            filtered_df = filtered_df[filtered_df["來源"].isin(selected_sources)]
                        if selected_keywords:
                            filtered_df = filtered_df[filtered_df["關鍵字"].isin(selected_keywords)]
                        if selected_matches:
                            filtered_df = filtered_df[filtered_df["是否比對到"].isin(selected_matches)]
                        if selected_paths:
                            filtered_df = filtered_df[filtered_df["逐字稿名稱"].isin(selected_paths)]

                        # ── 分頁列（共用 helper）──
                        _start, _end = _render_pagination(
                            total=len(filtered_df),
                            page_key="filter_page",
                            size_key="filter_page_size",
                            size_options=[10, 20, 30, 50],
                            btn_suffix="kw",
                        )
                        page_df = filtered_df.iloc[_start:_end].reset_index(drop=True)

                        # 建立顯示 DataFrame（只處理當頁）
                        display_df = page_df[["角色", "來源", "關鍵字", "是否比對到", "逐字稿時間"]].copy()
                        display_df.insert(0, "逐字稿",
                            page_df["檔案"].apply(lambda x: local_path_to_download_button(
                                str(x),
                                display_name=__import__('app.utils.media_reconcile', fromlist=['transcript_stem_to_audio_id']).transcript_stem_to_audio_id(os.path.splitext(str(x).replace("\\", "/").split("/")[-1])[0])
                            )))

                        # 逐字稿時間：依一般欄位顯示（配合 table 的 normal 換行）
                        # display_df["逐字稿時間"] 保持不變

                        # 回播音檔：只算當頁
                        display_df["音檔預覽"] = [
                            _audio_clip_player(str(f), str(t))
                            for f, t in zip(page_df["檔案"], page_df["逐字稿時間"])
                        ]

                        # 欄位順序：逐字稿, 角色, 來源, 關鍵字, 是否比對到, 逐字稿時間, 回播音檔
                        _kw_pcts = [
                            ("th:nth-child(1)", "20%"),  # 逐字稿
                            ("th:nth-child(2)", "10%"),   # 角色
                            ("th:nth-child(3)", "10%"),  # 來源
                            ("th:nth-child(4)", "10%"),  # 關鍵字
                            ("th:nth-child(5)", "10%"),  # 是否比对到
                            ("th:nth-child(6)", "20%"),  # 逐字稿時間
                            ("th:nth-child(7)", "20%"),  # 回播音檔
                        ]

                        _table_html = (
                            display_df.style
                            .format(escape=None)
                            .set_properties(**{
                                "vertical-align": "middle",
                                "white-space": "normal",
                                "word-break": "break-word",
                            })
                            .set_table_styles(
                                [
                                    {"selector": "table", "props": [("table-layout", "fixed"), ("width", "100%"), ("min-width", "800px")]},
                                    {"selector": "th",    "props": [("text-align", "center"), ("word-break", "break-word")]},
                                    # 回播音檔（第7欄）：不截斷、不換行
                                    {"selector": "td:nth-child(7)", "props": [
                                        ("overflow", "visible"),
                                        ("white-space", "nowrap"),
                                        ("padding", "4px 2px"),
                                    ]},
                                ]
                                + [{"selector": s, "props": [("width", w)]} for s, w in _kw_pcts]
                            )
                            .hide(axis='index')
                            .to_html()
                        )
                        # page marker 讓 Streamlit 每次換頁確認 HTML 不同，強制重渲染
                        _html = f'<!-- page={st.session_state.filter_page} rows={_start}-{_end} --><div style="overflow-x:auto;width:100%;">{_table_html}</div>'
                        st.markdown(_html, unsafe_allow_html=True)


                        if st.button("確認篩選條件"):
                            # 統一 timestamp
                            now_str = _now_tw().strftime("%Y%m%d_%H%M%S")
                            export_filename_filtered = f"篩選結果_{now_str}.xlsx"
                            
                            log_folder_path_filtered = init_project_log_folder(st.session_state.acceptance_id)
                            export_path_filtered = path_join(log_folder_path_filtered, export_filename_filtered)

                            # 建立記憶體下載版
                            excel_bytes_filtered = io.BytesIO()
                            filtered_df.to_excel(excel_bytes_filtered, index=False)
                            excel_bytes_filtered.seek(0)

                            # ✅ 直接儲存至專案資料夾 (project_logs)
                            write_and_protect(export_path_filtered, excel_bytes_filtered.getvalue())
                            
                            # ✅ 存到 session_state，避免 rerun 消失
                            st.session_state["excel_bytes_filtered"] = excel_bytes_filtered.getvalue()
                            st.session_state["export_filename_filtered"] = export_filename_filtered
                            st.session_state["export_path_filtered"] = export_path_filtered

                            # 顯示儲存結果與路徑
                            st.session_state["filtered_df_results_info"] = pd.DataFrame([{
                                "篩選路徑": export_path_filtered,
                                "篩選時間": _now_tw().strftime("%Y/%m/%d %H:%M:%S")
                            }])
                            st.session_state.df_results_filter_confirmed = True

                            append_log(st.session_state.acceptance_id, f"篩選完成：{export_path_filtered}")             
                            protect_file(os.path.join(log_folder_path_filtered, "操作紀錄.log"))

                # 4) 篩選完成後 → 永遠顯示下載與路徑
                if st.session_state.get("df_results_filter_confirmed", False):

                    st.markdown('<p style="font-size: 24px; font-weight: bold;">下載篩選比對結果</p>', unsafe_allow_html=True)
                    _df_fi = st.session_state.get("filtered_df_results_info", pd.DataFrame()).copy()
                    if not _df_fi.empty and "篩選路徑" in _df_fi.columns:
                        _df_fi["篩選路徑"] = _df_fi["篩選路徑"].apply(local_path_to_download_button)
                    st.markdown("<style>table th{text-align:center!important}</style>" + _df_fi.to_html(escape=False, index=True), unsafe_allow_html=True)

                    # # 顯示下載按鈕（用同一個檔名）
                    # st.success(f"篩選完成，已儲存至篩選結果路徑")
                    # st.download_button(
                    #     label="⬇️⬇️⬇️ 立即下載篩選結果 Excel",
                    #     data=st.session_state["excel_bytes_filtered"],
                    #     file_name=st.session_state.get("export_filename_filtered", "篩選結果.xlsx"),
                    #     mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    # )


        # ==================== 頁籤二：AI 質檢 ====================
        with tab2:
        # 初始化 session state
            if "qa_model_choice" not in st.session_state:
                st.session_state.qa_model_choice = "Gemma"
            if "qa_gemma_api_url" not in st.session_state:
                st.session_state.qa_gemma_api_url = os.getenv("GEMMA_API_URL", "http://on-premise-llm:8000/v1/chat/completions")

            if "qa_gemma_model_name" not in st.session_state:
                st.session_state.qa_gemma_model_name = "/mnt/model/gemma-3-27b-it-qat-compressed-tensors"
            if "qa_temperature" not in st.session_state:
                st.session_state.qa_temperature = 0.0
            if "qa_done" not in st.session_state:
                st.session_state.qa_done = False
            if "qa_ollama_api_url" not in st.session_state:
                st.session_state.qa_ollama_api_url = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
            if "qa_ollama_model_name" not in st.session_state:
                st.session_state.qa_ollama_model_name = "gpt-oss:20b"

            model_choice = "Gemma"


            # ── Clone 模式：自動帶入原始專案的題組設定 ──
            if st.session_state.get("is_clone", False):
                reuse_data = st.session_state.get("reuse_project_data") or {}
                src_acceptance_id = reuse_data.get("原始受理編號") or reuse_data.get("acceptance_id", "")
                
                # 初始化：如果還沒載入過 Clone 的檔案，就帶過來
                if src_acceptance_id and not st.session_state.get("qa_clone_initialized"):
                    src_project_folder = init_project_log_folder(src_acceptance_id)
                    src_qa_config_dir  = path_join(src_project_folder, "qa_config")

                    # 嘗試從來源專案的 meta.json 讀取真正儲存的檔名
                    try:
                        src_meta = _read_meta(src_project_folder)
                    except Exception:
                        src_meta = {}

                    # 優先使用 meta 記錄的原始路徑
                    src_audioitem = src_meta.get("qa_audioitem_path")
                    if not src_audioitem or not gcs_exists(src_audioitem):
                        src_audioitem = path_join(src_qa_config_dir, "audioitem.xlsx")

                    src_questionset = src_meta.get("qa_question_path")
                    if not src_questionset or not gcs_exists(src_questionset):
                        src_questionset = path_join(src_qa_config_dir, "questionset.xlsx")

                    # Fallback：從 reuse_data 的題組路徑清單直接取
                    if not gcs_exists(src_audioitem) or not gcs_exists(src_questionset):
                        _qs_paths = reuse_data.get("題組路徑清單", [])
                        if len(_qs_paths) >= 2:
                            if not gcs_exists(src_audioitem) and gcs_exists(_qs_paths[0]):
                                src_audioitem = _qs_paths[0]
                            if not gcs_exists(src_questionset) and gcs_exists(_qs_paths[1]):
                                src_questionset = _qs_paths[1]
                        elif len(_qs_paths) == 1:
                            if not gcs_exists(src_audioitem) and gcs_exists(_qs_paths[0]):
                                src_audioitem = _qs_paths[0]

                    if gcs_exists(src_audioitem) and gcs_exists(src_questionset):
                        # 複製到當前專案，保持原本的檔名
                        project_folder = init_project_log_folder(st.session_state.acceptance_id)
                        dst_qa_config  = path_join(project_folder, "qa_config")
                        if not USE_GCS:
                            os.makedirs(dst_qa_config, exist_ok=True)

                        _ai_fname = src_audioitem.replace("\\", "/").split("/")[-1]
                        _qs_fname = src_questionset.replace("\\", "/").split("/")[-1]
                        dst_audioitem   = path_join(dst_qa_config, _ai_fname)
                        dst_questionset = path_join(dst_qa_config, _qs_fname)

                        gcs_write_bytes(dst_audioitem,   gcs_read_bytes(src_audioitem))
                        gcs_write_bytes(dst_questionset, gcs_read_bytes(src_questionset))

                        st.session_state.qa_audioitem_path_temp = dst_audioitem
                        st.session_state.qa_question_path_temp  = dst_questionset

                    # 無論有無找到檔案都標記完成，避免每輪重試（找不到就讓使用者手動上傳）
                    st.session_state.qa_clone_initialized = True

            # ========== Step 6: 題組設定 ==========
            st.markdown('<p style="font-size: 36px; font-weight: bold;">上傳「檢核類別」及「檢核項目」</p>', unsafe_allow_html=True)
            
            # st.write("請  上傳 QA 設定檔案（支援 EXCEL, CSV；上限200MB）")

            # ── 防呆輔助函式 ──
            def _validate_audioitem(f):
                """回傳 (ok: bool, msg: str)"""
                try:
                    import pandas as pd
                    import os
                    # 為了檢查內容，必須讀取完整檔案，不能限制 nrows=1
                    df = pd.read_excel(f) if f.name.endswith(".xlsx") else pd.read_csv(f)
                    f.seek(0)
                    cols = [c.strip().lower() for c in df.columns]
                    missing = [c for c in ["audio_id", "item"] if c not in cols]
                    if missing:
                        return False, f"❌ **格式錯誤**：缺少必要欄位 `{'`, `'.join(missing)}`，請確認上傳的是 audioitem ，而非 questionset 或 keywords"
                    
                    # 檢查是否有空值 (排除完全空白的列)
                    # 先刪除全部都是 NaN 的列，再檢查特定欄位是否有空值
                    df_clean = df.dropna(how='all', subset=['audio_id', 'item'])
                    if df_clean[['audio_id', 'item']].isna().any().any() or (df_clean[['audio_id', 'item']] == "").any().any():
                         return False, "❌ **內容錯誤**：`audio_id` 或 `item` 欄位中存在空白值，請確保每一筆音檔對應的作業項目都已完整填寫。"
                    
                    # 檢查上傳的音檔是否都有出現在 audio_id 欄位
                    uploaded_audios = st.session_state.get("audio_file_names", [])
                    if uploaded_audios:
                        # 將 audio_id 欄位的所有值轉為字串去空白，並準備一個小寫版供比對
                        # Excel裡面的 audio_id 通常「沒有」副檔名
                        audio_ids_str = df["audio_id"].astype(str).str.strip().tolist()
                        audio_ids_lower = [a.lower() for a in audio_ids_str]
                        
                        missing_audios = []
                        for audio_name in uploaded_audios:
                            # 上傳的檔案名稱去副檔名（例如 01.ABA000..._12-49.mp3 -> 01.ABA000..._12-49）
                            audio_name_no_ext = os.path.splitext(audio_name)[0]
                            audio_name_no_ext_lower = audio_name_no_ext.lower()
                            
                            # 檢查「去副檔名」後的主檔名，是否存在於 audio_id 欄位中 (不分大小寫比對)
                            if audio_name_no_ext_lower not in audio_ids_lower:
                                missing_audios.append(audio_name)
                        
                        if missing_audios:
                            # 錯誤訊息中，列出找不到的「完整音檔名」，讓使用者知道是哪個檔案被判定為遺漏
                            return False, f"❌ **內容不符**：上傳的音檔 `{'`, `'.join(missing_audios)}` 未出現在 `audio_id` 欄位中，請檢查清單。"

                    return True, f"✅ 格式正確（含 `audio_id` / `item` 欄，且音檔有對應）"
                except Exception as e:
                    return False, f"❌ 讀取失敗：{e}"

            def _validate_questionset(f):
                """回傳 (ok: bool, msg: str)"""
                try:
                    import openpyxl as _xl
                    import pandas as pd
                    
                    if not f.name.endswith(".xlsx"):
                        return False, "❌ **格式錯誤**：questionset必須包含多個工作表（fixed/flexible），請上傳 Excel (.xlsx) 格式，不支援 CSV。"
                        
                    wb = _xl.load_workbook(f, read_only=True)
                    f.seek(0)
                    sheets = [s.strip().lower() for s in wb.sheetnames]
                    missing = [s for s in ["fixed", "flexible"] if s not in sheets]
                    if missing:
                        return False, f"❌ **格式錯誤**：缺少工作表 `{'`, `'.join(missing)}`，請確認上傳的是 questionset ，而非 audioitem 或 keywords"
                        
                    # 1. 檢查 fixed 頁籤
                    try:
                        df_fixed = pd.read_excel(f, sheet_name="fixed")
                        # 必填欄位檢查
                        req_cols_fixed = ["question_category", "question_text"]
                        missing_f = [c for c in req_cols_fixed if c not in df_fixed.columns]
                        if missing_f:
                            return False, f"❌ **格式錯誤**：`fixed` 工作表缺少必要欄位 `{'`, `'.join(missing_f)}`"
                            
                        # 檢查 fixed 是否有空值
                        df_f_clean = df_fixed.dropna(how='all', subset=req_cols_fixed)
                        if df_f_clean[req_cols_fixed].isna().any().any() or (df_f_clean[req_cols_fixed] == "").any().any():
                            return False, "❌ **內容錯誤**：questionset `fixed` 工作表中存在空白格子，請確保每一題的分類與內容都已完整填寫。"
                    except Exception as e:
                        return False, f"❌ 無法讀取questionset的 fixed 工作表：{e}"

                    # 第二階段：檢查 flexible 頁籤裡面的 item，是否涵蓋了 audio_item 裡面的 item
                    try:
                        f.seek(0)
                        df_flex = pd.read_excel(f, sheet_name="flexible")
                        
                        req_cols_flex = ["item", "question_category", "question_text"]
                        missing_fl = [c for c in req_cols_flex if c not in df_flex.columns]
                        if missing_fl:
                            return False, f"❌ **格式錯誤**：questionset的 `flexible` 工作表中缺少必要欄位 `{'`, `'.join(missing_fl)}`"

                        # 檢查 flexible 是否有空值
                        df_fl_clean = df_flex.dropna(how='all', subset=req_cols_flex)
                        if df_fl_clean[req_cols_flex].isna().any().any() or (df_fl_clean[req_cols_flex] == "").any().any():
                            return False, "❌ **內容錯誤**：questionset `flexible` 工作表中存在空白格子，請確保每一題的作業項目、分類與內容都已完整填寫。"

                        qs_items = set(df_fl_clean["item"].astype(str).str.strip())
                    except Exception as e:
                        return False, f"❌ 無法讀取questionset的 flexible 工作表：{e}"
                        
                    # 2. 嘗試取得目前上傳或歷史的 audio_item 的資料
                    audio_item_file = st.session_state.get("qa_audioitem_file_uploader")
                    audio_item_path = st.session_state.get("qa_audioitem_path_temp")
                    
                    df_audio = None
                    try:
                        if audio_item_file:
                            audio_item_file.seek(0)
                            df_audio = pd.read_excel(audio_item_file) if audio_item_file.name.endswith(".xlsx") else pd.read_csv(audio_item_file)
                        elif audio_item_path and gcs_exists(audio_item_path) and not st.session_state.get("qa_remove_audioitem"):
                            if USE_GCS:
                                df_audio = pd.read_excel(BytesIO(gcs_read_bytes(audio_item_path)))
                            elif audio_item_path.endswith(".xlsx"):
                                df_audio = pd.read_excel(audio_item_path)
                            else:
                                df_audio = pd.read_csv(audio_item_path)
                    except Exception as e:
                        pass # 若無法讀取音檔項目，則跳過此項交叉比對
                        
                    # 3. 如果成功取得音檔項目，進行交集比對
                    if df_audio is not None and "item" in df_audio.columns:
                        audio_items = set(df_audio["item"].dropna().astype(str).str.strip())
                        missing_items = audio_items - qs_items
                        if missing_items:
                            return False, f"❌ **項目短少**：audioitem (`audio_item`) 中出現了 `{'`, `'.join(missing_items)}`，但questionset檔案的 `flexible` 工作表中沒有定義這些項目的題目！請修正。"

                    return True, f"✅ 格式正確（含 `fixed` / `flexible` 且項目吻合）"
                    
                except Exception as e:
                    return False, f"❌ 讀取失敗：{e}"

            # 1. 顯示上傳器（加上視覺區塊與即時驗證）

            # 準備下載用的 Base64 檔案連結產生函式，以及 Icon 圖片
            import base64
            def get_download_link(file_path, file_name, link_text=""):
                try:
                    with open(file_path, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode()
                        # 使用一個簡單但好看的 Excel SVG Icon 或者是圖片網址
                        icon_url = "https://cdn-icons-png.flaticon.com/512/732/732220.png"
                        return f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{file_name}" title="下載範例檔" style="text-decoration: none;"><img src="{icon_url}" width="24" style="vertical-align: middle; margin-left: 10px;"> {link_text}</a>'
                except FileNotFoundError:
                    return '<span style="color:red; font-size:12px; margin-left:10px;">(未找到範例檔)</span>'

            # ── 藍色區塊：audio_item ──
            audio_sample_path = os.path.join(BASE_DIR, "templates", "audioitem_sample.xlsx")
            audio_text = f"點擊下載範例"
            st.markdown(f'<span style="font-size: 18px;">檢核類別：{get_download_link(audio_sample_path, "audioitem_sample.xlsx")} {audio_text}</span>', unsafe_allow_html=True)
            
            audioitem_file = st.file_uploader(
                audio_text,
                label_visibility="collapsed",
                type=["xlsx", "csv"],
                key="qa_audioitem_file_uploader"
            )
            if audioitem_file:
                _ok, _msg = _validate_audioitem(audioitem_file)
                if _ok:
                    st.success(_msg)
                else:
                    st.error(_msg)

            # ── 橘色區塊：questionset ──
            qs_sample_path = os.path.join(BASE_DIR, "templates", "questionset_sample.xlsx")
            qs_text = f"點擊下載範例"
            st.markdown(f'<span style="font-size: 18px;">檢核項目：{get_download_link(qs_sample_path, "questionset_sample.xlsx")} {qs_text}</span>', unsafe_allow_html=True)
            
            question_file = st.file_uploader(
                qs_text,
                label_visibility="collapsed",
                type=["xlsx"],
                key="qa_question_file_uploader"
            )
            if question_file:
                _ok, _msg = _validate_questionset(question_file)
                if _ok:
                    st.success(_msg)
                else:
                    st.error(_msg)
                    # st.caption("💡 請確認上傳的是「questionset」，而非audioitem或關鍵字檔")

            # 2. 顯示歷史/Clone帶入的檔案（附刪除按鈕）
            if st.session_state.get("is_clone") and (st.session_state.get("qa_audioitem_path_temp") or st.session_state.get("qa_question_path_temp")):
                st.markdown("🔁 載入歷史設定：")
                
                # 刪除機制
                if st.session_state.get("qa_remove_audioitem"):
                    st.session_state.qa_audioitem_path_temp = None
                    st.session_state.qa_remove_audioitem = False
                if st.session_state.get("qa_remove_question"):
                    st.session_state.qa_question_path_temp = None
                    st.session_state.qa_remove_question = False

                if st.session_state.get("qa_audioitem_path_temp"):
                    c1, c2 = st.columns([8, 1])
                    with c1:
                        _ai_disp = st.session_state.qa_audioitem_path_temp.replace("\\", "/").split("/")[-1]
                        st.markdown(f"📄 **{_ai_disp}** (audioitem)")
                    with c2:
                        if st.button("❌", key="btn_remove_qa_audioitem"):
                            st.session_state.qa_remove_audioitem = True
                            st.rerun()

                if st.session_state.get("qa_question_path_temp"):
                    c1, c2 = st.columns([8, 1])
                    with c1:
                        _qs_disp = st.session_state.qa_question_path_temp.replace("\\", "/").split("/")[-1]
                        st.markdown(f"📄 **{_qs_disp}** (questionset)")
                    with c2:
                        if st.button("❌", key="btn_remove_qa_question"):
                            st.session_state.qa_remove_question = True
                            st.rerun()

            # 3. 確定使用按鈕
            if st.button("確定使用設定檔", key="btn_confirm_qa_settings"):
                if not st.session_state.get("acceptance_id"):
                    st.error("❌ 請先建立專案（Step 0）")
                else:
                    project_folder = init_project_log_folder(st.session_state.acceptance_id)
                    qa_config_dir = path_join(project_folder, "qa_config")
                    if not USE_GCS:
                        os.makedirs(qa_config_dir, exist_ok=True)

                    # 處理 audioitem
                    final_audioitem_path = None
                    if audioitem_file:
                        final_audioitem_path = path_join(qa_config_dir, audioitem_file.name)
                        gcs_write_bytes(final_audioitem_path, bytes(audioitem_file.getbuffer()))
                    elif st.session_state.get("qa_audioitem_path_temp"):
                        final_audioitem_path = st.session_state.qa_audioitem_path_temp

                    # 處理 questionset
                    final_question_path = None
                    if question_file:
                        final_question_path = path_join(qa_config_dir, question_file.name)
                        gcs_write_bytes(final_question_path, bytes(question_file.getbuffer()))
                    elif st.session_state.get("qa_question_path_temp"):
                        final_question_path = st.session_state.qa_question_path_temp

                    # 驗證
                    if not final_audioitem_path or not final_question_path:
                        # 反映當下空白狀態：清除 qa_config 與 session_state
                        if USE_GCS:
                            for _p in gcs_list_paths(qa_config_dir):
                                try:
                                    gcs_delete(_p)
                                except Exception as e:
                                    print(f"清除 qa_config 失敗 {_p}: {e}")
                        elif os.path.exists(qa_config_dir):
                            for _f in os.listdir(qa_config_dir):
                                _fp = os.path.join(qa_config_dir, _f)
                                if os.path.isfile(_fp):
                                    try:
                                        os.remove(_fp)
                                    except Exception as e:
                                        print(f"清除 qa_config 失敗 {_f}: {e}")
                        st.session_state.pop("qa_audioitem_path", None)
                        st.session_state.pop("qa_question_path", None)
                        st.session_state.pop("qa_settings_confirmed", None)
                        st.warning("❗ 請確保已上傳/帶入 audioitem 與 questionset 兩份檔案。")
                    else:
                        # 驗證 audioitem 格式，不合格就擋下來
                        try:
                            if USE_GCS:
                                _df_check = pd.read_excel(BytesIO(gcs_read_bytes(final_audioitem_path)))
                            elif final_audioitem_path.endswith(".xlsx"):
                                _df_check = pd.read_excel(final_audioitem_path)
                            else:
                                _df_check = pd.read_csv(final_audioitem_path)
                            _cols = [c.strip().lower() for c in _df_check.columns]
                            _missing = [c for c in ["audio_id", "item"] if c not in _cols]
                        except Exception as _e:
                            _missing = ["讀取失敗"]
                        if _missing:
                            st.error(f"❌ 格式錯誤：audioitem 缺少必要欄位 `{'`, `'.join(_missing)}`，請重新上傳正確的 audioitem 檔案")
                            st.session_state.qa_audioitem_valid = False
                            st.stop()

                        st.session_state.qa_audioitem_path = final_audioitem_path
                        st.session_state.qa_audioitem_valid = True

                        # 驗證 questionset 格式，需有 fixed / flexible 工作表
                        try:
                            import openpyxl as _xl2
                            if USE_GCS:
                                _wb = _xl2.load_workbook(BytesIO(gcs_read_bytes(final_question_path)), read_only=True)
                            else:
                                _wb = _xl2.load_workbook(final_question_path, read_only=True)
                            _sheets = [s.strip().lower() for s in _wb.sheetnames]
                            _missing_q = [s for s in ["fixed", "flexible"] if s not in _sheets]
                        except Exception as _e:
                            _missing_q = ["讀取失敗"]
                        if _missing_q:
                            st.error(f"❌ 格式錯誤：questionset 缺少工作表 `{'`, `'.join(_missing_q)}`，請重新上傳正確的 questionset 檔案")
                            st.session_state.qa_questionset_valid = False
                            st.stop()

                        st.session_state.qa_question_path = final_question_path
                        st.session_state.qa_questionset_valid = True

                        # 🧹 同步清理資料夾：如果 qa_config_dir 內有未被使用的舊檔案（如被新上傳覆蓋的舊 Clone 檔），則刪除之
                        if USE_GCS:
                            for _p in gcs_list_paths(qa_config_dir):
                                if _p not in [final_audioitem_path, final_question_path]:
                                    try:
                                        gcs_delete(_p)
                                    except Exception as e:
                                        print(f"無法刪除未使用的設定檔 {_p}: {e}")
                        elif os.path.exists(qa_config_dir):
                            for f in os.listdir(qa_config_dir):
                                f_path = os.path.join(qa_config_dir, f)
                                if os.path.isfile(f_path) and f_path not in [final_audioitem_path, final_question_path]:
                                    try:
                                        os.remove(f_path)
                                    except Exception as e:
                                        print(f"無法刪除未使用的設定檔 {f}: {e}")
                        
                        append_log(st.session_state.acceptance_id, f"設定questionset檔案：{final_question_path}")
                        append_log(st.session_state.acceptance_id, f"設定 audio_item：{final_audioitem_path}")

                        st.session_state.qa_settings_confirmed = True
                        st.session_state.qa_btn_disabled = False
                        _ai_name = final_audioitem_path.replace("\\", "/").split("/")[-1]
                        _qs_name = final_question_path.replace("\\", "/").split("/")[-1]
                        st.success(f"""✅ 已套用設定：
- 音檔項目：{_ai_name}
- 題組：{_qs_name}""")
            
            # ========== Step 7: 執行質檢 ==========
            st.markdown('----------------------------------')
            st.markdown('<p style="font-size: 36px; font-weight: bold;">彙整質檢結果</p>', unsafe_allow_html=True)
            
            # 自動找到專案資料夾中的所有 JSON 檔案
            json_files = []  # 預設空清單，避免後續 NameError
            if st.session_state.get("acceptance_id"):
                project_folder = init_project_log_folder(st.session_state.acceptance_id)
                transcript_folder = path_join(project_folder, "逐字稿")

                # 直接掃逐字稿子資料夾裡所有 .json
                json_files = []
                if USE_GCS:
                    from app.utils.gcs import list_paths as _list_paths, GCSPath
                    _all_json = [GCSPath(p) for p in _list_paths(transcript_folder) if str(p).endswith(".json")]
                    _main_json = [p for p in _all_json if "_right_" not in str(p) and "_left_" not in str(p)]
                    json_files = _main_json if _main_json else _all_json
                else:
                    import pathlib
                    if os.path.exists(transcript_folder):
                        _all_json = [f for f in pathlib.Path(transcript_folder).iterdir() if f.suffix == ".json"]
                        _main_json = [f for f in _all_json if "_right_" not in f.stem and "_left_" not in f.stem]
                        json_files = _main_json if _main_json else _all_json
                

                # # Debug: 顯示搜尋路徑
                # with st.expander("🔍 搜尋路徑資訊（Debug）"):
                #     st.write(f"**專案資料夾：** `{project_folder}`")
                #     st.write(f"**逐字稿資料夾：** `{transcript_folder}`")
                #     st.write(f"**資料夾是否存在：** {os.path.exists(transcript_folder)}")
                #     st.write(f"**搜尋模式：** `*_transcript_openaiwhisper_{WHISPER_MODEL_SIZE}.json`")
                #     if os.path.exists(transcript_folder):
                #         all_files = list(pathlib.Path(transcript_folder).rglob("*.json"))
                #         st.write(f"**找到的所有 JSON 檔案：** {len(all_files)} 個")
                #         for f in all_files:
                #             st.caption(f"  • {f}")
                #     else:
                #         st.warning(f"⚠️ 逐字稿資料夾不存在：{transcript_folder}")
                #         st.warning("⚠️ 請先完成 Step 1/Step 2 取得逐字稿")
                
                if json_files:
                    st.info(f"📁 找到 {len(json_files)} 個主音檔逐字稿")
                    
                    # 顯示檔案列表（可展開）
                    with st.expander("查看檔案列表"):
                        for f in json_files:
                            st.caption(f"• {f.name}")
                else:
                    st.warning("⚠️ 專案資料夾中沒有找到逐字稿 JSON 檔案")
                    st.warning("⚠️ 請先完成 Step 1/Step 2 取得逐字稿")
            
            # ====== 預估等待時間計算與顯示 ======
            if st.session_state.get("qa_question_path") and st.session_state.get("qa_audioitem_path") and json_files:
                try:
                    import pandas as pd
                    # 1. 取得題組與題數（GCS 用 BytesIO，本機直接讀路徑）
                    if USE_GCS:
                        _q_bytes = BytesIO(gcs_read_bytes(st.session_state.qa_question_path))
                        df_fixed = pd.read_excel(_q_bytes, sheet_name="fixed")
                        _q_bytes.seek(0)
                        df_flex = pd.read_excel(_q_bytes, sheet_name="flexible")
                        df_audio = pd.read_excel(BytesIO(gcs_read_bytes(st.session_state.qa_audioitem_path)))
                    else:
                        df_fixed = pd.read_excel(st.session_state.qa_question_path, sheet_name="fixed")
                        df_flex  = pd.read_excel(st.session_state.qa_question_path, sheet_name="flexible")
                        df_audio = pd.read_excel(st.session_state.qa_audioitem_path)
                    num_fixed = len(df_fixed)
                    flex_counts = df_flex.groupby("item").size().to_dict()

                    # 2. 取得音檔清單映射（已在上方讀取）
                    
                    # 3. 計算總題數
                    total_q = 0
                    file_q_counts = {}  # 記錄每一個 json 檔被分配到幾題，用來 debug 和寫 log
                    
                    # 預先建立乾淨的 audio_id -> item 對照表（Excel 欄位本來就是乾淨名稱）
                    audio_dict = {}
                    if 'audio_id' not in df_audio.columns or 'item' not in df_audio.columns:
                        raise ValueError("audioitem缺少必要欄位")
                    for _, row in df_audio.dropna(subset=['audio_id', 'item']).iterrows():
                        aid = str(row['audio_id']).strip().lower()  # Excel 欄位已是乾淨名稱
                        item_val = str(row['item']).strip()
                        if aid and aid != 'nan':
                            audio_dict[aid] = item_val
                    print(f"audio_dict: {audio_dict}")

                    from app.utils.media_reconcile import transcript_stem_to_audio_id as _ts2aid
                    for jf in json_files:
                        jname = jf.name.lower()
                        # 將 JSON 檔名还原成音檔名（副檔名 + _{model} tag）
                        json_base = _ts2aid(jname.replace(".json", ""))
                        print(f"json_base: {json_base}")
                        
                        # 直接用 json 主檔名去字典裡面查 (如果完全命中就拿，否則預設未知)
                        item = audio_dict.get(json_base, "未知")
                        print(f"item: {item}")
                        
                        # # 如果完全命中失敗，退回「包含」比對 (以防 json 檔名跟 excel 有些微出入)
                        # if item == "未知":
                        #     for aid_excel, item_excel in audio_dict.items():
                        #         # 雙向比對，但加上長度防護，避免 "01" 等過短字串造成誤判
                        #         if len(aid_excel) > 4 and (aid_excel in json_base or json_base in aid_excel):
                        #             item = item_excel
                        #             print(f"item: {item_excel}")
                        #             break
                                
                        file_q = num_fixed + flex_counts.get(item, 0)
                        print(f"num_fixed + flex_counts = {num_fixed} + {flex_counts.get(item, 0)} = {file_q}")
                        file_q_counts[jname] = file_q  # 把這份音檔的題數存起來
                        total_q += file_q
                        
                    # 4. 定義各模型單題預估時間 (秒) - 依實際測試經驗設定
                    model_avg_times = {
                        "Gemini": 6.0,
                        "AzureGPT": 3.0,                    
                        "Gemma": 6.0,
                    }
                    
                    choice = st.session_state.get("qa_model_choice", "Gemini")
                    avg_time = model_avg_times.get(choice, 10.0)
                    total_wait_sec = total_q * avg_time
                    
                    # 轉換為分鐘和秒以便閱讀
                    wait_minutes = int(total_wait_sec // 60)
                    wait_seconds = int(total_wait_sec % 60)
                    time_str = f"{wait_minutes} 分 {wait_seconds} 秒" if wait_minutes > 0 else f"{wait_seconds} 秒"

                    # st.info(
                        # f"⏱️ **預估等待時間**：質檢題數 (**{total_q} 題**) × 平均單題質檢時間 (**{avg_time} 秒**) = 預估等待 **{time_str}**"
                    # )
                except Exception as e:
                    # 計算失敗時解鎖按鈕，但不呼叫 st.rerun()（避免無限 rerun loop）
                    st.session_state.qa_btn_disabled = False
                    
            if "qa_btn_disabled" not in st.session_state:
                st.session_state.qa_btn_disabled = False
            # 切換 tab 再回來：若上次質檢已完成，自動解鎖讓使用者可以重新執行
            elif st.session_state.get("qa_done", False):
                st.session_state.qa_btn_disabled = False
                
            def disable_qa_btn():
                st.session_state.qa_btn_disabled = True

            # 等待時間動態顯示目前已移到 Spinner 內部
            
            # ========== Step 7: 執行按鈕 ==========
            if st.button("🚀 執行質檢", key="qa_start_button", disabled=st.session_state.qa_btn_disabled, on_click=disable_qa_btn):
                # 檢查必要條件
                if not st.session_state.get("acceptance_id"):
                    st.error("❌ 請先建立專案（Step 0）")
                    st.session_state.qa_btn_disabled = False # Re-enable button on error
                    st.stop()
                elif not st.session_state.get("qa_question_path") or not st.session_state.get("qa_audioitem_path"):
                    st.error("❌ 請先上傳 audio_item 和 questionset")
                    st.session_state.qa_btn_disabled = False
                    st.stop()
                elif not st.session_state.get("qa_audioitem_valid", False):
                    st.error("❌ audioitem格式錯誤，請重新上傳正確的檔案後再按「確定使用設定檔」")
                    st.session_state.qa_btn_disabled = False
                    st.stop()
                elif not st.session_state.get("qa_questionset_valid", False):
                    st.error("❌ questionset格式錯誤，請重新上傳正確的questionset檔案後再按「確定使用設定檔」")
                    st.session_state.qa_btn_disabled = False
                    st.stop()
                elif not st.session_state.get("qa_settings_confirmed", False):
                    st.error("❌ 請先點擊「確定使用設定檔」確認設定後，再執行質檢")
                    st.session_state.qa_btn_disabled = False
                    st.stop()
                elif not json_files:
                    st.error("❌ 專案資料夾中沒有找到逐字稿 JSON 檔案")
                    st.session_state.qa_btn_disabled = False # Re-enable button on error
                    st.stop()
                else:
                    # ── 每次執行前清空上一次的質檢結果 ──
                    for _k in [
                        "qa_done", "qa_results",
                        "qa_show_filter",
                        "qa_confirm_query", "qa_confirmed_status", "qa_confirmed_audio_ids",
                        "qa_filter_confirmed", "qa_filter_excel_bytes", "qa_filter_export_filename",
                        "qa_filter_export_path", "qa_filter_export_info",
                        "qa_current_page", "qa_last_filter",
                    ]:
                        st.session_state.pop(_k, None)

                    # 初始化模型
                    try:
                        model = qa_agent.GemmaModel(
                            api_url=st.session_state.qa_gemma_api_url,
                            model_name=st.session_state.qa_gemma_model_name,
                            temperature=st.session_state.qa_temperature,
                        )
                        st.info(f"✅ Gemma 模型已初始化（{st.session_state.qa_gemma_model_name}）")

                        # 用於檔名的 LLM 標籤
                        llm_label = "Gemma"
                        st.session_state["qa_llm_label"] = llm_label

                        # Terminal 印出 / 操作紀錄
                        print(f"[QA] 使用模型：{llm_label}")
                        
                        # 設定輸出目錄為專案資料夾的 qa_results 子目錄
                        project_folder = init_project_log_folder(st.session_state.acceptance_id)
                        qa_output_dir = path_join(project_folder, "qa_results")
                        if not USE_GCS:
                            os.makedirs(qa_output_dir, exist_ok=True)

                        # 讀取剛剛上面計算出來的預估時間參數（若存在）
                        total_q_display = vars().get('total_q', '未知')
                        avg_time_display = vars().get('avg_time', '未知')
                        time_str_display = vars().get('time_str', '未知')
                        
                        spinner_msg = f"⏱️ 正在執行 AI 質檢... 預估等待時間：質檢題數 ({total_q_display} 題) × 平均單題質檢時間 ({avg_time_display} 秒) = 預估等待 {time_str_display}"
                        
                        # 執行批次質檢
                        append_log(st.session_state.acceptance_id, f"開始批次質檢，使用模型：{llm_label}，共 {len(json_files)} 個檔案")
                        
                        with st.spinner(spinner_msg):
                            results = []
                            progress_bar = st.progress(0)
                            
                            import time
                            
                            for idx, json_file in enumerate(json_files, 1):
                                try:
                                    st.caption(f"處理中 [{idx}/{len(json_files)}]: {json_file.name}")
                                    
                                    # 開始計時
                                    start_time = time.time()
                                    
                                    result = qa_agent.run_qa_on_transcript_json(
                                        INPUT_JSON=str(json_file),
                                        model=model,
                                        question_set_path=st.session_state.qa_question_path,
                                        audio_item_path=st.session_state.qa_audioitem_path,
                                        output_dir=qa_output_dir
                                    )
                                    
                                    # 結束計時
                                    end_time = time.time()
                                    elapsed = end_time - start_time
                                    
                                    # 讀取該檔案剛剛被估算的題數
                                    # 注意：這裡使用剛剛在前一個 if 區塊算出的 file_q_counts 字典
                                    q_counts_dict = vars().get('file_q_counts', {})
                                    this_file_q = q_counts_dict.get(json_file.name.lower(), '未知')
                                    
                                    # 印出實際花費時間與總題數
                                    msg = f"[系統實測] 檔案 {json_file.name} 總題數: {this_file_q} 質檢花費時間: {elapsed:.2f} 秒"
                                    print(msg)
                                    append_log(st.session_state.acceptance_id, msg)
                                    
                                    results.append(result)
                                    progress_bar.progress(idx / len(json_files))
                                except Exception as e:
                                    st.warning(f"⚠️ 處理 {json_file.name} 時發生錯誤：{e}")
                                    append_log(st.session_state.acceptance_id, f"質檢錯誤 ({json_file.name})：{e}")
                            
                            st.session_state.qa_results = results
                            st.session_state.qa_done = True
                            append_log(st.session_state.acceptance_id, f"批次質檢完成，成功處理 {len(results)} 個檔案，結果儲存至：{qa_output_dir}")
                            st.success(f"✅ 批次質檢完成！成功處理 {len(results)} 個檔案")#\n\n結果已儲存至：{qa_output_dir}
                            
                            # 自動生成質檢報告 Excel
                            try:
                                # st.info("📊 正在生成質檢報告 Excel...")
                                
                                # 讀取 audioitem.xlsx 建立 audio_id 到 item 的對應
                                if USE_GCS:
                                    audioitem_df = pd.read_excel(BytesIO(gcs_read_bytes(st.session_state.qa_audioitem_path)), engine='openpyxl')
                                else:
                                    audioitem_df = pd.read_excel(st.session_state.qa_audioitem_path, engine='openpyxl')
                                # audio_item_map 用小寫 key，與 load_question_sets.py 正規化一致
                                audio_item_map = {
                                    str(k).strip().lower(): v
                                    for k, v in zip(audioitem_df['audio_id'], audioitem_df['item'])
                                }
                                st.session_state["qa_audio_item_map"] = audio_item_map  # 供篩選器使用

                                # 建立 audio_id → 逐字稿完整路徑 的對照表
                                import re as _re
                                _tp_all = st.session_state.get("transcript_paths", [])
                                _aid_to_tpath = {}
                                from app.utils.media_reconcile import transcript_stem_to_audio_id as _ts2aid
                                for _p in _tp_all:
                                    _stem = os.path.splitext(os.path.basename(_p))[0]
                                    _base = _ts2aid(_stem)
                                    _aid_to_tpath[_base] = _p

                                # 準備報告資料
                                report_data = []
                                question_number = 1
                                
                                for result in results:
                                    audio_id = result.get("id", "未知")
                                    answers = result.get("acquired_answer", [])
                                    
                                    # 從 audioitem.xlsx 中查找作業項目（用小寫比對）
                                    item = audio_item_map.get(str(audio_id).strip().lower(), "未知")
                                    
                                    for ans in answers:
                                        # 找到 answer_key 和 answer_value
                                        answer_value = None
                                        for k, v in ans.items():
                                            if k.startswith("answer_"):
                                                answer_value = v
                                                break
                                        
                                        # 取得是否題屬性
                                        is_yesno = ans.get("yesno", False)
                                        
                                        report_data.append({
                                            "音檔名稱": audio_id,
                                            "作業項目": item,
                                            "質檢題組": ans.get("question_category", ""),
                                            "質檢問題": ans.get("question", ""),
                                            "是非題": is_yesno,
                                            "AI回答": answer_value if answer_value else "",
                                            "AI理由": ans.get("reason", ""),
                                            "逐字稿時間": ans.get("evidence", []),  # 稍後在 DataFrame 中 format
                                            "逐字稿路徑": _aid_to_tpath.get(audio_id, "")
                                        })
                                
                                # 建立 DataFrame
                                report_df = pd.DataFrame(report_data)
                                


                                # 先格式化 逐字稿時間
                                report_df['逐字稿時間'] = report_df['逐字稿時間'].apply(fmt_evidence)

                                # ── Step 1：修正閘門題的 AI回答（沒有「投資型」關鍵字 → 強制改「否」）──
                                gate_mask = report_df['質檢問題'].str.contains('是否為投資型商品', na=False)
                                needs_fix = gate_mask & (report_df['AI回答'].astype(str) == '是') & \
                                            (~report_df['逐字稿時間'].str.contains('投資型', na=False)) 
                                report_df.loc[needs_fix, 'AI回答'] = '否' #「逐字稿時間」如果沒有包含「投資型」這三個字，程式會強制將 AI 回答修改為「否」

                                # ── Step 2：用修正後的 AI回答 建立閘門對照表 ──
                                invest_gate_map = {}
                                if gate_mask.any():
                                    invest_gate_map = (
                                        report_df[gate_mask]
                                        .set_index('音檔名稱')['AI回答']
                                        .astype(str)
                                        .to_dict()
                                    )

                                # ── Step 3：計算檢核點 & AI質檢結果 ──
                                report_df['檢核點'] = report_df.apply(get_checkpoints, axis=1)
                                report_df['AI質檢結果'] = report_df.apply(lambda r: get_qa_result(r, invest_gate_map), axis=1)

                                # 選取並排序欄位
                                report_df = report_df.rename(columns={'音檔名稱': '逐字稿'})
                                report_df['AI錯誤註記'] = ""
                                report_df = report_df[[
                                    '作業項目', '逐字稿', '質檢題組', '質檢問題',
                                    'AI質檢結果', 'AI回答', 'AI理由', '逐字稿時間', '是非題', '檢核點', '逐字稿路徑', 'AI錯誤註記'
                                ]]
                                
                                
                                # 儲存到專案資料夾的 qa_results（加入時間戳記）
                                qa_report_filename = f"質檢結果_{_now_tw().strftime('%Y%m%d_%H%M%S')}_{st.session_state.get('qa_llm_label', 'LLM')}.xlsx"
                                report_path = path_join(qa_output_dir, qa_report_filename)
                                if USE_GCS:
                                    _rpt_buf = BytesIO()
                                    report_df.to_excel(_rpt_buf, index=False, engine='openpyxl')
                                    gcs_write_bytes(report_path, _rpt_buf.getvalue())
                                else:
                                    report_df.to_excel(report_path, index=False, engine='openpyxl')
                                st.session_state["qa_report_path"] = report_path
                                
                                # ── 把題組路徑寫入 meta.json ──
                                try:
                                    _update_meta_field(project_folder,
                                        qa_audioitem_path=str(st.session_state.get("qa_audioitem_path", "")),
                                        qa_question_path=str(st.session_state.get("qa_question_path", "")),
                                        qa_report_path=report_path,
                                        qa_llm=llm_label)
                                except Exception as _me:
                                    print(f"⚠️ 無法更新 meta.json QA 路徑：{_me}")
                                
                                # 寫入 log
                                append_log(st.session_state.acceptance_id, f"自動生成質檢報告：{report_path}")
                                
                                st.success(f"✅ 質檢報告已自動生成並儲存至：\n\n{report_path}")
                                
                            except Exception as e:
                                st.warning(f"⚠️ 質檢報告生成失敗：{e}")
                                append_log(st.session_state.acceptance_id, f"質檢報告生成錯誤：{e}")
                    
                    except Exception as e:
                        st.error(f"❌ 質檢過程發生錯誤：{e}")
                        append_log(st.session_state.acceptance_id, f"質檢錯誤：{e}")
                        import traceback
                        st.code(traceback.format_exc())
                        
                st.session_state.qa_btn_disabled = False
                st.rerun()
            # ========== Step 8: 結果顯示 ==========
            # st.markdown('----------------------------------')
            
            if st.session_state.get("qa_done", False):
                results = st.session_state.get("qa_results", [])
                
                if results:
                    st.success(f"✅ 質檢完成，共處理 {len(results)} 個檔案")
                    
                    # ── 質檢結果路徑 ──
                    report_path = st.session_state.get("qa_report_path", "")
                    
                    st.markdown('<p style="font-size: 24px; font-weight: bold;">下載質檢結果</p>', unsafe_allow_html=True)
                    _df_qa = pd.DataFrame([{"質檢報告路徑": local_path_to_download_button(report_path)}])
                    st.markdown("<style>table th{text-align:center!important}</style>" + _df_qa.to_html(escape=False, index=True), unsafe_allow_html=True)
                    
                    # # ── 立即下載按鈕 ──
                    # if report_path and gcs_exists(report_path):
                    #     st.download_button(
                    #         label="⬇️⬇️⬇️ 立即下載質檢結果 Excel",
                    #         data=gcs_read_bytes(report_path),
                    #         file_name=report_path.replace("\\", "/").split("/")[-1],
                    #         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    #     )
                    # else:
                    #     st.info("質檢報告尚未生成，請先執行質檢")
                    
                    # ── 使用篩選器按鈕 ──
                    if st.button("使用篩選器", key="qa_show_filter_btn"):
                        st.session_state["qa_show_filter"] = True
                    
                    # ── 篩選器區域（點擊後才顯示）──
                    if st.session_state.get("qa_show_filter", False):
                        
                        # Step 1：將結果轉換為 DataFrame 並套用格式化邏輯
                        # 這是為了讓 UI 顯示的狀態與 Excel 報告一致（摘要和詳細結果共用）
                        _qa_aim = st.session_state.get("qa_audio_item_map", {})
                        all_items_data = []
                        for result in results:
                            audio_id = result.get("id", "未知")
                            for ans in result.get("acquired_answer", []):
                                answer_value = None
                                for k, v in ans.items():
                                    if k.startswith("answer_"):
                                        answer_value = v
                                        break

                                all_items_data.append({
                                    "audio_id": audio_id,
                                    "ans": ans,
                                    "作業項目": _qa_aim.get(str(audio_id).strip().lower(), "未知"),
                                    "質檢題組": ans.get("question_category", ""),
                                    "質檢問題": ans.get("question", ""),
                                    "是非題": ans.get("yesno", False),
                                    "AI回答": answer_value if answer_value else "",
                                    "AI理由": ans.get("reason", ""),
                                    "逐字稿時間": ans.get("evidence", [])
                                })
                        
                        df_ui = pd.DataFrame(all_items_data)
                        
                        # 在 DataFrame 建立音檔名稱的 mapping (因為 get_qa_result 需要 '音檔名稱')
                        df_ui['音檔名稱'] = df_ui['audio_id']
                        
                        # 處理閘門題修補與最終狀態
                        if not df_ui.empty:
                            df_ui['_evidence_str'] = df_ui['逐字稿時間'].apply(lambda evs: " ".join(e.get('text', '') for e in evs if isinstance(e, dict)))
                            gate_mask = df_ui['質檢問題'].str.contains('是否為投資型商品', na=False)
                            needs_fix = gate_mask & (df_ui['AI回答'].astype(str) == '是') & \
                                        (~df_ui['_evidence_str'].str.contains('投資型', na=False))
                            df_ui.loc[needs_fix, 'AI回答'] = '否'
                            
                            invest_gate_map = {}
                            if gate_mask.any():
                                invest_gate_map = (
                                    df_ui[gate_mask]
                                    .set_index('音檔名稱')['AI回答']
                                    .astype(str)
                                    .to_dict()
                                )
                            
                            df_ui['status'] = df_ui.apply(lambda r: get_qa_result(r, invest_gate_map), axis=1)
                            df_ui['檢核點'] = df_ui.apply(get_checkpoints, axis=1)

                        # 摘要結果
                        st.markdown('<p style="font-size: 24px; font-weight: bold;">摘要</p>', unsafe_allow_html=True)
                        if not df_ui.empty:
                            # 依據 audio_id 分組統計各種狀態的數量
                            summary_df = df_ui.groupby('audio_id')['status'].value_counts().unstack(fill_value=0).reset_index()
                            summary_df.rename(columns={'audio_id': 'Audio ID'}, inplace=True)
                            
                            # 確保必要的欄位存在
                            for col in ['正常', '異常', '不用分正常異常']:
                                if col not in summary_df.columns:
                                    summary_df[col] = 0
                                    
                            # 計算總題數
                            summary_df['總題數'] = summary_df['正常'] + summary_df['異常'] + summary_df['不用分正常異常']
                            
                            # 重新排列欄位順序以利閱讀
                            if '不用分正常異常' in summary_df.columns:
                                summary_df.rename(columns={'不用分正常異常': '是否為投資型商品'}, inplace=True)
                            summary_df = summary_df[['Audio ID', '總題數', '正常', '異常', '是否為投資型商品']]
                            st.dataframe(summary_df, use_container_width=True)
                        else:
                            st.info("沒有分析資料")
                        
                        # 詳細結果（分頁 + 篩選）
                        st.markdown('<p style="font-size: 24px; font-weight: bold;">篩選器</p>', unsafe_allow_html=True)
                        
                        # 轉回 list of dict 給原本的 UI 渲染邏輯用
                        all_items = df_ui.to_dict('records') if not df_ui.empty else []
                        
                        # Step 2：篩選控制（狀態 / 作業項目 / 逐字稿 / 質檢題組）
                        # 為了做到連動，先算出基底的「作業項目」
                        all_work_items  = sorted(set(item.get("作業項目", "") for item in all_items if item.get("作業項目")))

                        # 行1：狀態（獨立一行）
                        selected_status = st.radio(
                            "狀態",
                            options=["全部", "正常", "異常"],
                            horizontal=True,
                            key="qa_filter_status"
                        )

                        # 行2：作業項目 -> 逐字稿 -> 質檢題組 (階層連動)
                        fc1, fc2, fc3 = st.columns([2, 3, 3])
                        
                        # (1) 作業項目 (最上層)
                        with fc1:
                            selected_work_items = st.multiselect(
                                "作業項目",
                                options=all_work_items,
                                default=[],
                                key="qa_filter_work_item"
                            )
                            
                        # 第二層：根據作業項目過濾可用的 逐字稿
                        items_after_work  = [i for i in all_items if not selected_work_items or i.get("作業項目") in selected_work_items]
                        available_audio_ids = sorted(set(i["audio_id"] for i in items_after_work))
                        
                        # ⚠️ 防呆：若目前選中的逐字稿不在 available 裡，將其從 session_state 清除，以免 Streamlit 報錯
                        if "qa_filter_audio" in st.session_state:
                            valid_audio_state = [a for a in st.session_state["qa_filter_audio"] if a in available_audio_ids]
                            if len(valid_audio_state) != len(st.session_state["qa_filter_audio"]):
                                st.session_state["qa_filter_audio"] = valid_audio_state

                        with fc2:
                            selected_audio_ids = st.multiselect(
                                "逐字稿",
                                options=available_audio_ids,
                                default=[],
                                key="qa_filter_audio"
                            )

                        # 第三層：根據作業項目與逐字稿過濾可用的 質檢題組
                        items_after_audio = [i for i in items_after_work if not selected_audio_ids or i["audio_id"] in selected_audio_ids]
                        available_categories = sorted(set(i.get("質檢題組", "") for i in items_after_audio if i.get("質檢題組")))

                        # ⚠️ 防呆：若目前選中的題組不在 available 裡，將其從 session_state 清除
                        if "qa_filter_category" in st.session_state:
                            valid_category_state = [c for c in st.session_state["qa_filter_category"] if c in available_categories]
                            if len(valid_category_state) != len(st.session_state["qa_filter_category"]):
                                st.session_state["qa_filter_category"] = valid_category_state

                        with fc3:
                            selected_categories = st.multiselect(
                                "質檢題組",
                                options=available_categories,
                                default=[],
                                key="qa_filter_category"
                            )

                        # 篩選條件變更 → 自動收起表格
                        _current_qa_filters = {
                            "status": selected_status,
                            "audio_ids": selected_audio_ids,
                            "work_items": selected_work_items,
                            "categories": selected_categories,
                        }
                        if _current_qa_filters != st.session_state.get("last_qa_filters", {}):
                            st.session_state["qa_confirm_query"] = False
                            st.session_state["qa_current_page"] = 0
                            st.session_state["last_qa_filters"] = _current_qa_filters

                        # 確認查詢按鈕
                        if st.button("確認查詢", key="qa_confirm_query_btn"):
                            st.session_state["qa_confirm_query"] = True
                            st.session_state["qa_current_page"] = 0
                            st.session_state["qa_confirmed_status"]      = selected_status
                            st.session_state["qa_confirmed_audio_ids"]   = selected_audio_ids
                            st.session_state["qa_confirmed_work_items"]  = selected_work_items
                            st.session_state["qa_confirmed_categories"]  = selected_categories

                        # 只有按下確認查詢後才顯示結果
                        if st.session_state.get("qa_confirm_query", False):
                            confirmed_status      = st.session_state.get("qa_confirmed_status", "全部")
                            confirmed_audio_ids   = st.session_state.get("qa_confirmed_audio_ids", [])
                            confirmed_work_items  = st.session_state.get("qa_confirmed_work_items", [])
                            confirmed_categories  = st.session_state.get("qa_confirmed_categories", [])

                            filtered_items = [
                                item for item in all_items
                                if (confirmed_status == "全部" or item["status"] == confirmed_status)
                                and (not confirmed_audio_ids  or item["audio_id"]          in confirmed_audio_ids)
                                and (not confirmed_work_items or item.get("作業項目", "")  in confirmed_work_items)
                                and (not confirmed_categories or item.get("質檢題組", "")  in confirmed_categories)
                            ]
                            
                            # ── 分頁列（共用 helper）──
                            _qa_start, _qa_end = _render_pagination(
                                total=len(filtered_items),
                                page_key="qa_current_page",
                                size_key="qa_page_size",
                                size_options=[10, 20, 30],
                                btn_suffix="qa",
                            )
                            page_items = filtered_items[_qa_start:_qa_end]
                            st.markdown('<p style="text-align:right;font-size:12px;color:#1a73e8;margin:0;">往右拉看完整欄位 →</p>', unsafe_allow_html=True)
                            
                            if not page_items:
                                st.info("沒有符合篩選條件的結果")
                            else:
                                # 建立 audio_id → 逐字稿完整路徑 的對照表
                                import re as _re
                                _tp_all = list(st.session_state.get("transcript_paths", []))
                                _aid_to_tpath = {}
                                from app.utils.media_reconcile import transcript_stem_to_audio_id as _ts2aid
                                for _p in _tp_all:
                                    _stem = os.path.splitext(os.path.basename(_p))[0]
                                    _base = _ts2aid(_stem)
                                    _aid_to_tpath[_base] = _p

                                # session 重啟後 transcript_paths 可能為空，直接掃資料夾補充
                                _proj_ts_folder = os.path.join(
                                    init_project_log_folder(st.session_state.acceptance_id), "逐字稿"
                                )
                                if os.path.isdir(_proj_ts_folder):
                                    for _fn in os.listdir(_proj_ts_folder):
                                        if _fn.lower().endswith(".txt"):
                                            _fp2 = os.path.join(_proj_ts_folder, _fn)
                                            _b2  = _ts2aid(os.path.splitext(_fn)[0])
                                            if _b2 not in _aid_to_tpath:
                                                _aid_to_tpath[_b2] = _fp2

                                # 合併 evidence 時間戳 → 單一播放器
                                _ts_re = _re.compile(r'\[(\d+:\d+:\d+\.\d+)\s*--\s*(\d+:\d+:\d+\.\d+)\]')
                                def _ev_to_player(audio_id, evidence):
                                    _tpath = _aid_to_tpath.get(audio_id, "")
                                    if not _tpath or not evidence:
                                        return "—"
                                    def _pms(t):
                                        h, mi, s = t.split(":")
                                        return int(h)*3600000 + int(mi)*60000 + round(float(s)*1000)
                                    starts, ends = [], []
                                    for ev in evidence:
                                        m = _ts_re.search(str(ev.get("raw_timestamp") or ""))
                                        if m:
                                            starts.append(_pms(m.group(1)))
                                            ends.append(_pms(m.group(2)))
                                    if not starts:
                                        return "—"
                                    def _fmt(ms):
                                        h = ms//3600000; ms %= 3600000
                                        mi = ms//60000;  ms %= 60000
                                        return f"{h:02d}:{mi:02d}:{ms/1000:06.3f}"
                                    merged = f"[{_fmt(min(starts))} -- {_fmt(max(ends))}]"
                                    return _audio_clip_player(_tpath, merged)

                                # ── 載入人工回饋（每次 render 從檔案重讀，確保即時反映 file server 寫入）──
                                import json as _json
                                _fb_file = os.path.join(
                                    init_project_log_folder(st.session_state.acceptance_id),
                                    "qa_feedback.json"
                                )
                                if os.path.exists(_fb_file):
                                    with open(_fb_file, "r", encoding="utf-8") as _ff:
                                        st.session_state["qa_feedback"] = _json.load(_ff)
                                else:
                                    st.session_state["qa_feedback"] = {}
                                _qa_fb = st.session_state["qa_feedback"]

                                # ── 計算 file server feedback URL ──
                                _fs_host = os.getenv("FILE_SERVER_HOST", "").strip()
                                if not _fs_host:
                                    try:
                                        _fs_host = st.context.headers.get("host", "").split(":")[0]
                                    except Exception:
                                        pass
                                if not _fs_host:
                                    try:
                                        import socket as _sk
                                        _s = _sk.socket(_sk.AF_INET, _sk.SOCK_DGRAM)
                                        _s.connect(("8.8.8.8", 80))
                                        _fs_host = _s.getsockname()[0]
                                        _s.close()
                                    except Exception:
                                        _fs_host = "localhost"
                                _fs_feedback_url = f"http://{_fs_host}:8503/qa-feedback"

                                # ── 可展開欄位 helper ──
                                import html as _html
                                import json as _json_js

                                def _make_expandable(text, uid):
                                    _s = str(text).strip() if text is not None else ""
                                    if not _s:
                                        return ""
                                    safe = _html.escape(_s).replace('\n', '<br>')
                                    return (
                                        f'<details style="max-width:420px">'
                                        f'<summary style="cursor:pointer;color:#1a73e8;'
                                        f'font-size:0.9em;list-style:none;outline:none">'
                                        f'▶ 點擊展開</summary>'
                                        f'<div style="white-space:pre-wrap;word-break:break-word;'
                                        f'line-height:1.6;padding-top:4px">{safe}</div>'
                                        f'</details>'
                                    )

                                # ── 建立互動式 HTML 表格（st.components.v1.html）──
                                _COL_WIDTHS = ["5%","5%","5%","10%","5%","5%","14%","14%","14%","8%","10%"]
                                _COL_NAMES  = ["作業項目","逐字稿","質檢題組","質檢問題","AI質檢結果",
                                               "AI回答","AI理由","逐字稿時間","音檔預覽","人工檢視回饋","人工備註"]

                                _fb_file_js = _fb_file.replace("\\", "/")

                                _style = """<style>
body{margin:0;padding:0}
table.qa{table-layout:fixed;width:100%;min-width:1300px;border-collapse:collapse;font-size:13px}
table.qa th{background:#f0f2f6;text-align:center;padding:6px 4px;word-break:break-word;border:1px solid #e0e0e0}
table.qa td{vertical-align:middle;white-space:normal;word-break:break-word;padding:4px 6px;border:1px solid #e8e8e8}
table.qa td:nth-child(10){text-align:center}
table.qa td:nth-child(9){overflow:visible;white-space:nowrap;padding:4px 2px}
.fb-sel{width:90%;padding:2px 4px;font-size:12px;border-radius:4px;border:1px solid #ccc;cursor:pointer}
.fb-inp{width:100%;padding:2px 4px;font-size:12px;border-radius:4px;border:1px solid #ccc;box-sizing:border-box}
</style>"""

                                # 初始高度要足夠大（避免 JS 回報前截斷）；_sendHeight 會立即縮到實際高度
                                _qa_html_height = max(300, 60 + 150 * len(page_items))

                                _script = f"""<script>
var FB_URL="{_fs_feedback_url}";
var FB_FILE="{_fb_file_js}";
function saveFb(key,record){{
  fetch(FB_URL,{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{file:FB_FILE,key:key,record:record}})
  }}).catch(function(e){{console.error('saveFb:',e)}});
}}
function onSel(el,rowId){{
  var r=JSON.parse(document.getElementById('rec_'+rowId).value);
  r['人工檢視回饋']=el.value;
  r['人工備註']=document.getElementById('n'+rowId).value;
  saveFb(r['_key'],r);
}}
function onNote(el,rowId){{
  var r=JSON.parse(document.getElementById('rec_'+rowId).value);
  r['人工檢視回饋']=document.getElementById('s'+rowId).value;
  r['人工備註']=el.value;
  saveFb(r['_key'],r);
}}
function _sendHeight(){{
  var el=document.getElementById('qa-content');
  if(!el) return;
  var h=el.offsetHeight + 10;
  window.parent.postMessage({{isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:h}},'*');
  if (window.frameElement) {{
    window.frameElement.style.height = h + 'px';
  }}
}}
window.addEventListener('load',_sendHeight);
document.addEventListener('toggle',_sendHeight,true);
window.addEventListener('resize',_sendHeight);
if (typeof ResizeObserver !== 'undefined') {{
  var ro = new ResizeObserver(function(entries) {{
    _sendHeight();
  }});
  var _qc=document.getElementById('qa-content');
  if(_qc) ro.observe(_qc);
}}
</script>"""

                                _thead = "".join(
                                    f'<th style="width:{w}">{n}</th>'
                                    for w, n in zip(_COL_WIDTHS, _COL_NAMES)
                                )
                                _rows_html = []
                                for _ri, item in enumerate(page_items):
                                    _aid    = item["audio_id"]
                                    _tpath  = _aid_to_tpath.get(_aid, "")
                                    _evs    = item.get("逐字稿時間", [])
                                    _ev_txt = "\n".join(
                                        f"{ev.get('raw_timestamp','')} {ev.get('text','')}"
                                        for ev in _evs if isinstance(ev, dict)
                                    )
                                    _fb_key  = f"{_aid}||{item.get('質檢問題', '')}"
                                    _fb      = _qa_fb.get(_fb_key, {})
                                    # 相容舊格式 {"回饋":..., "備註":...} 和新格式 {"人工檢視回饋":..., "人工備註":...}
                                    _fb_val  = _fb.get("人工檢視回饋", _fb.get("回饋", ""))
                                    _fb_note = _fb.get("人工備註", _fb.get("備註", ""))

                                    _stem    = os.path.splitext(str(_tpath).replace("\\", "/").split("/")[-1])[0]
                                    _dl_name = _ts2aid(_stem) if _tpath else _aid
                                    _col_dl  = local_path_to_download_button(_tpath, display_name=_dl_name) if _tpath else _aid

                                    _status_color = "#d32f2f" if item.get("status") == "異常" else "#388e3c"
                                    _sel_err = "selected" if _fb_val == "錯誤" else ""

                                    # 完整 record（寫入 qa_feedback.json 的欄位）
                                    _static_record = {
                                        "_key":       _fb_key,
                                        "作業項目":   item.get("作業項目", ""),
                                        "逐字稿":     _aid,
                                        "質檢題組":   item.get("質檢題組", ""),
                                        "質檢問題":   item.get("質檢問題", ""),
                                        "AI質檢結果": item.get("status", ""),
                                        "AI回答":     item.get("AI回答", ""),
                                        "AI理由":     item.get("ans", {}).get("reason", "") or item.get("AI理由", ""),
                                        "逐字稿時間": fmt_evidence(item.get("逐字稿時間", [])),
                                        "是非題":     item.get("是非題", False),
                                        "檢核點":     item.get("檢核點", ""),
                                        "逐字稿路徑": str(_tpath),
                                        "人工檢視回饋": _fb_val,
                                        "人工備註":   _fb_note,
                                    }
                                    _rec_json = _html.escape(_json_js.dumps(_static_record, ensure_ascii=False))

                                    _rows_html.append(
                                        f'<tr>'
                                        f'<td>{_html.escape(item.get("作業項目",""))}</td>'
                                        f'<td>{_col_dl}</td>'
                                        f'<td>{_html.escape(item.get("質檢題組",""))}</td>'
                                        f'<td>{_html.escape(item.get("質檢問題",""))}</td>'
                                        f'<td style="color:{_status_color};text-align:center;font-weight:bold">'
                                        f'{_html.escape(item.get("status",""))}</td>'
                                        f'<td>{_html.escape(item.get("AI回答",""))}</td>'
                                        f'<td>{_make_expandable(item.get("AI理由",""), f"r{_qa_start}_{_ri}")}</td>'
                                        f'<td>{_make_expandable(_ev_txt, f"t{_qa_start}_{_ri}")}</td>'
                                        f'<td style="overflow:visible;white-space:nowrap">{_ev_to_player(_aid, _evs)}</td>'
                                        f'<td>'
                                        f'<input type="hidden" id="rec_{_ri}" value="{_rec_json}">'
                                        f'<select id="s{_ri}" class="fb-sel" onchange="onSel(this,{_ri})">'
                                        f'<option value="">—</option>'
                                        f'<option value="錯誤" {_sel_err}>● 錯誤</option>'
                                        f'</select>'
                                        f'</td>'
                                        f'<td>'
                                        f'<input id="n{_ri}" class="fb-inp" type="text"'
                                        f' value="{_html.escape(_fb_note)}" placeholder="備註..."'
                                        f' onblur="onNote(this,{_ri})">'
                                        f'</td>'
                                        f'</tr>'
                                    )

                                _qa_interactive_html = (
                                    _style + _script
                                    + f'<div id="qa-content">'
                                    + f'<div style="overflow-x:auto;width:100%;">'
                                    + f'<table class="qa"><thead><tr>{_thead}</tr></thead>'
                                    + f'<tbody>{"".join(_rows_html)}</tbody></table>'
                                    + f'</div>'
                                    + f'</div>'
                                )
                                # _qa_html_height 已在 _script 前計算
                                st.components.v1.html(_qa_interactive_html, height=_qa_html_height, scrolling=False)


                            # ── 確認篩選條件 ──
                            if st.button("確認篩選條件", key="qa_filter_confirm_btn"):
                                now_str = _now_tw().strftime("%Y%m%d_%H%M%S")
                                export_filename = f"篩選質檢結果_{now_str}_{st.session_state.get('qa_llm_label', 'LLM')}.xlsx"
                                
                                # 儲存至專案 qa_results 資料夾
                                project_folder = init_project_log_folder(st.session_state.acceptance_id)
                                qa_results_dir = path_join(project_folder, "qa_results")
                                if not USE_GCS:
                                    os.makedirs(qa_results_dir, exist_ok=True)
                                export_path = path_join(qa_results_dir, export_filename)
                                
                                # 將篩選結果轉為 DataFrame（欄位與 qareport.xlsx 統一）
                                export_rows = []
                                for q_num, item in enumerate(filtered_items, 1):
                                    # 使用已格式化過的狀態與檢核點
                                    export_rows.append({
                                        "逐字稿": item["audio_id"],
                                        "作業項目": item.get("作業項目", "未知"),  # 若 filter array 沒 item 就為空
                                        "質檢題組": item.get('質檢題組', ''),
                                        "質檢問題": item.get('質檢問題', ''),
                                        "是非題": item.get('是非題', False),
                                        "檢核點": item.get('檢核點', ''),
                                        "AI回答": item.get('AI回答', ''),
                                        "AI理由": item.get('ans', {}).get("reason", ""),
                                        "逐字稿時間": fmt_evidence(item.get("逐字稿時間", [])),
                                        "AI質檢結果": item["status"],
                                        "逐字稿路徑": _aid_to_tpath.get(item["audio_id"], ""),
                                        "AI錯誤註記": ""
                                    })
                                # EXPORT_COLUMNS 對齊主要報表
                                EXPORT_COLUMNS = ['作業項目', '逐字稿', '質檢題組', '質檢問題', 'AI質檢結果', 'AI回答', 'AI理由', '逐字稿時間', '是非題', '檢核點', '逐字稿路徑', 'AI錯誤註記']
                                export_df = pd.DataFrame(export_rows, columns=EXPORT_COLUMNS) if export_rows else pd.DataFrame(columns=EXPORT_COLUMNS)

                                
                                # 存到記憶體
                                excel_bytes = io.BytesIO()
                                export_df.to_excel(excel_bytes, index=False)
                                excel_bytes.seek(0)
                                
                                # 存到本機 / GCS
                                gcs_write_bytes(export_path, excel_bytes.getvalue())
                                
                                # 存到 session_state
                                st.session_state["qa_filter_excel_bytes"] = excel_bytes.getvalue()
                                st.session_state["qa_filter_export_filename"] = export_filename
                                st.session_state["qa_filter_export_path"] = export_path
                                st.session_state["qa_filter_export_info"] = pd.DataFrame([{
                                    "篩選質檢結果路徑": export_path,
                                    "篩選時間": _now_tw().strftime("%Y/%m/%d %H:%M:%S")
                                }])
                                st.session_state["qa_filter_confirmed"] = True
                            
                            # ── 篩選完成後永遠顯示路徑 + 下載 ──
                            if st.session_state.get("qa_filter_confirmed", False):
                                st.markdown('<p style="font-size: 24px; font-weight: bold;">下載篩選質檢結果</p>', unsafe_allow_html=True)
                                _df_qf = st.session_state.get("qa_filter_export_info", pd.DataFrame()).copy()
                                if not _df_qf.empty and "篩選質檢結果路徑" in _df_qf.columns:
                                    _df_qf["篩選質檢結果路徑"] = _df_qf["篩選質檢結果路徑"].apply(local_path_to_download_button)
                                st.markdown("<style>table th{text-align:center!important}</style>" + _df_qf.to_html(escape=False, index=True), unsafe_allow_html=True)
                                st.success("篩選完成，已儲存至篩選質檢結果路徑")
                                # st.download_button(
                                #     label="⬇️⬇️⬇️ 立即下載篩選質檢結果 Excel",
                                #     data=st.session_state["qa_filter_excel_bytes"],
                                #     file_name=st.session_state.get("qa_filter_export_filename", "篩選質檢結果.xlsx"),
                                #     mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                #     key="qa_filter_download_btn"
                                # )

            # else:
            #     st.info("尚未執行質檢")





# ➤ 4. 歷史結果查看頁面
elif st.session_state.project_type == "歷史結果查看":
    st.markdown('<p style="font-size: 36px; font-weight: bold;">📋 歷史結果查看</p>', unsafe_allow_html=True)
    print("✅ 進入歷史結果查看頁面")

    # Step 1：初始化 df_history、history_filters
    st.session_state.history = load_history_from_logs()
    df_history = pd.DataFrame(st.session_state.history)

    if not df_history.empty:
        df_history["建立日期"] = df_history["受理編號"].map(lambda x: str(x).split("_")[0])
    else:
        df_history["建立日期"] = []

    if "history_filters" not in st.session_state:
        print(st.session_state.get("employee_id", "尚未輸入"))
        st.session_state.history_filters = {
            "date": "",
            "empid": st.session_state.get("employee_id", "all"),
            "unit": "all",
            "id": "all"
        }
    else:
        # 若 filters 是 all 而且 employee_id 有指定，就預設填入
        if (
            st.session_state.history_filters.get("empid") == "all" and
            st.session_state.get("employee_id", "all") != "all"
        ):
            st.session_state.history_filters["empid"] = st.session_state.get("employee_id")

    if "history_query_triggered" not in st.session_state:
        st.session_state.history_query_triggered = False

    # Step 2：建立四個交叉過濾的選項欄位
    def get_filtered_df(df, filters):
        df_filtered = df.copy()
        if filters["date"]:
            df_filtered = df_filtered[df_filtered["建立日期"].str.startswith(filters["date"])]
        if filters["empid"] != "all":
            df_filtered = df_filtered[df_filtered["員工編號"] == filters["empid"]]
        if filters["unit"] != "all":
            df_filtered = df_filtered[df_filtered["受理單位"] == filters["unit"]]
        if filters["id"] != "all":
            df_filtered = df_filtered[df_filtered["受理編號"] == filters["id"]]
        return df_filtered

    filters = st.session_state.history_filters
    col1, col2, col3, col4 = st.columns(4)

    # 建立日期
    with col1:
        date_input = st.text_input("建立日期（例如 202507）", value=filters["date"])

    # 員工編號（根據當前「建立日期」過濾）
    with col2:
        df_empid = get_filtered_df(df_history, {
            "date": date_input, "empid": "all", "unit": "all", "id": "all"
        }) #用日期產出小df
        empid_options = ["all"] + sorted(df_empid["員工編號"].dropna().unique()) if "員工編號" in df_empid.columns else ["all"]

        # 嘗試從 session 中取得 employee_id
        session_empid = st.session_state.get("employee_id", "all")
        print(f"session_empid:{session_empid}")

        if session_empid not in empid_options:
            session_empid = "all"

        empid_input = st.selectbox("員工編號", empid_options, #小df員工編號候選清單
                                index=empid_options.index(session_empid)) 
        print(f"empid_input:{empid_input}")
        print(f"empid_option:{empid_options}")
        print(f"empid_input_index:{empid_options.index(session_empid)}")

    # 受理單位（根據當前「建立日期」＋「員編」過濾）
    with col3:
        df_unit = get_filtered_df(df_history, {
            "date": date_input, "empid": empid_input, "unit": "all", "id": "all"
        })
        unit_options = ["all"] + sorted(df_unit["受理單位"].dropna().unique()) if "受理單位" in df_unit.columns else ["all"]
        unit_input = st.selectbox("受理單位", unit_options,
                                index=unit_options.index(filters["unit"]) if filters["unit"] in unit_options else 0) #如果 filters["unit"] 有在選單中，選擇該項；否則預設選 0（也就是 "all"）

    # 受理編號（根據前三欄過濾）
    with col4:
        df_id = get_filtered_df(df_history, {
            "date": date_input, "empid": empid_input, "unit": unit_input, "id": "all"
        })
        id_options = ["all"] + sorted(df_id["受理編號"].dropna().unique()) if "受理編號" in df_id.columns else ["all"]
        id_input = st.selectbox("受理編號", id_options,
                                index=id_options.index(filters["id"]) if filters["id"] in id_options else 0)
    
    # Step 5：如果任一欄位改變，更新 session 並 rerun
    new_filters = {
        "date": date_input,
        "empid": empid_input,
        "unit": unit_input,
        "id": id_input        
    }

    if new_filters != st.session_state.history_filters:
        st.session_state.history_filters = new_filters
        st.session_state.history_query_triggered = False

    # Step 5：確認查詢按鈕
    if st.button("確認查詢"):
        print("✅ 查詢結果已觸發，準備畫表格和按鈕")
        st.session_state.history_query_triggered = True

    # Step 6：顯示查詢結果
    if st.session_state.history_query_triggered:
        final_filtered_df = get_filtered_df(df_history, st.session_state.history_filters)
        if not final_filtered_df.empty:
            for col in ["關鍵字路徑", "比對結果路徑"]:
                final_filtered_df[col] = final_filtered_df[col].apply(local_path_to_download_button)
            final_filtered_df["專案預覽"] = final_filtered_df["專案預覽"].apply(local_path_to_http)
            # 題組：多個路徑組合成小 HTML
            def fmt_topic_paths(paths):
                if not paths:
                    return "-"
                return "<br>".join(local_path_to_download_button(p) for p in paths if p)
            final_filtered_df["questionset"] = final_filtered_df["題組路徑清單"].apply(fmt_topic_paths)
            # 質檢結果：單個路徑
            final_filtered_df["質檢結果"] = final_filtered_df["質檢結果路徑"].apply(
                lambda p: local_path_to_download_button(p) if p else "-"
            )
        desired_columns = ["建立日期", "員工編號", "受理單位", "專案預覽", "關鍵字路徑", "比對結果路徑", "questionset", "質檢結果"]
        # 表頭別名（只影響顯示）
        header_alias = {
            "關鍵字路徑": "關鍵字",
            "比對結果路徑": "比對結果",
            "questionset": "音檔項目及題組",
            "質檢結果": "質檢結果",
        }        
        if not final_filtered_df.empty and all(col in final_filtered_df.columns for col in desired_columns):
            # 顯示表格標題欄
            header_cols = st.columns(len(desired_columns) + 1)  # 多一欄放「編輯」按鈕
            for i, col_name in enumerate(desired_columns):
                header_cols[i].markdown(f"**{header_alias.get(col_name, col_name)}**")#(f"**{col_name}**")
            header_cols[-1].markdown("**操作**")  # 顯示編輯欄位標題

            # 逐列顯示資料 + 編輯按鈕
            for i, row in final_filtered_df.iterrows():
                cols = st.columns(len(desired_columns) + 1)  # 同樣多一欄放「編輯」按鈕

                for j, col_name in enumerate(desired_columns):
                    if col_name in ["專案預覽", "關鍵字路徑", "比對結果路徑", "questionset", "質檢結果"]:
                        cols[j].markdown(row[col_name], unsafe_allow_html=True)  # HTML欄位用markdown顯示
                    else:
                        cols[j].write(str(row[col_name]))  # 其他欄位正常顯示
                
                # 建立唯一 key 避免重複錯誤
                edit_key = f"edit_{row['受理編號']}"

                if cols[-1].button("編輯", key=edit_key):  # 點編輯按鈕
                    print('✅ 點編輯按鈕')
                    # 1) 宣告 clone 模式
                    st.session_state.reuse_mode = "audio_and_transcript"
                    st.session_state["is_clone"] = True                  

                    # 2) 準備這次要 clone 的資料
                    st.session_state.reuse_project_data = {
                        "原始受理編號": row.get("受理編號",""),
                        "員工編號": row.get("員工編號",""),
                        "受理單位": row.get("受理單位","未知"),
                        "受理單位代碼": row.get("受理單位代碼","4"),
                        "切角色模式": row.get("切角色模式"),
                        "音檔路徑清單": row.get("音檔路徑清單"),
                        "逐字稿路徑清單": row.get("逐字稿路徑清單"),
                        "關鍵字路徑": row.get("關鍵字路徑"),
                        "比對結果路徑": row.get("比對結果路徑"),
                        "逐字稿來源": row.get("逐字稿來源", ""),
                        "題組路徑清單": row.get("題組路徑清單", []),
                    }              
                    print(f"原始受理編號:{st.session_state.reuse_project_data['原始受理編號']}")
                    print(f"reuse_data:{st.session_state.reuse_project_data}")

                    # 3) 這是一個全新的 clone 流程 → 重置流程控制與殘留
                    st.session_state.step = 0
                    st.session_state.stt_done = False
                    for k in [
                        "acceptance_id","audio_folder",
                        "audio_file_paths","transcript_paths",
                        "uploaded_keywords_path","result_path",
                        "df_results","show_results","log_header_written"
                    ]:
                        st.session_state.pop(k, None)

                    # 儲存重用資料到 session_state
                    st.session_state.clone_initialized = False
                    st.session_state.clone_kw_initialized = False
                    # 3) 讓下一輪「允許預填一次」+ 標記來源
                    st.session_state.clone_prefilled = False
                    st.session_state.clone_source = st.session_state.reuse_project_data['原始受理編號']


                    # 設定跳轉參數
                    st.session_state.force_page_jump = True  # 加入跳轉 flag
                    st.query_params["page"] = "開新專案"
                    st.rerun()

        else:
            st.warning("⚠️ 找不到符合條件的歷史檔案，請確認查詢條件。")
