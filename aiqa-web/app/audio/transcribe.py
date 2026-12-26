"""音檔轉逐字稿模組的 Client 代理版本 (呼叫 whisper-service)"""
import os
import time
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from app.utils.config import WHISPER_MODEL_SIZE
from app.audio.whisper_client import WhisperClient

_TW_TZ = ZoneInfo("Asia/Taipei")

WHISPER_MIN_FREE_VRAM_GB = float(os.getenv("WHISPER_MIN_FREE_VRAM_GB", "9"))
WHISPER_VRAM_WAIT_TIMEOUT_SEC = int(os.getenv("WHISPER_VRAM_WAIT_TIMEOUT_SEC", "600"))

def _now_tw() -> datetime:
    return datetime.now(_TW_TZ)

def _ts() -> str:
    return _now_tw().strftime("%Y-%m-%d %H:%M:%S%z")

def is_lock_busy() -> bool:
    """非阻塞查詢：檢查 whisper-service 上的 GPU 鎖是否忙碌"""
    from app.audio.whisper_client import WHISPER_SERVICE_URL as _WSURL
    try:
        url = f"{_WSURL}/queue"
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            return res.json().get("is_gpu_busy", False)
    except Exception as e:
        print(f"[{_ts()}] is_lock_busy error: {e}")
    return False

def get_jobs_ahead(job_id: str) -> list:
    """取得排在指定 job_id 前面的任務清單"""
    from app.audio.whisper_client import WHISPER_SERVICE_URL as _WSURL
    try:
        url = f"{_WSURL}/queue"
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            queue = res.json().get("queue", [])
            for i, item in enumerate(queue):
                if item["job_id"] == job_id:
                    return queue[:i]
            return queue
    except Exception as e:
        print(f"[{_ts()}] get_jobs_ahead error: {e}")
    return []

def transcribe_folder_fifo(
    input_folder: str,
    model=None,
    output_dir: str = None,
    model_size: str = WHISPER_MODEL_SIZE,
    include_exts=(".mp3", ".wav", ".mp4", ".m4a"),
    job_id: str = None,
    include_basenames: set = None,
    status_callback=None,
    user_split: bool = False
):
    """
    呼叫 whisper-service 進行非同步 FIFO 轉錄，並在本地端輪詢最新進度，
    適時觸發 status_callback 更新 UI。
    """
    import uuid
    if job_id is None:
        job_id = str(uuid.uuid4())

    basenames_list = list(include_basenames) if include_basenames else None

    # 1. 提交 Job 到 whisper-service
    print(f"[{_ts()}] 提交轉錄任務到 backend: job_id={job_id}")
    submit_res = WhisperClient.submit_job(
        input_folder=input_folder,
        output_dir=output_dir,
        model_size=model_size,
        job_id=job_id,
        include_basenames=basenames_list,
        user_split=user_split
    )
    
    # 2. 輪詢 Job 狀態
    error_count = 0
    max_errors = 5
    
    while True:
        try:
            status_data = WhisperClient.get_job_status(job_id)
            error_count = 0 # 重置連續錯誤計數
            
            status = status_data.get("status")
            message = status_data.get("message", "")
            current_file = status_data.get("current_file")
            progress = status_data.get("progress", "")
            details = status_data.get("details") or {}
            
            # 對 status_callback 做包裝
            if status_callback:
                # 這裡把 details 傳給 callback
                # details 包含了後端真實執行時產生的狀態
                cb_dict = {"state": status, "message": message, "file": current_file, "progress": progress}
                if details:
                    # 如果有 details，就把 details 的所有欄位 merge 進來 (以細節為主)
                    cb_dict.update(details)
                status_callback(cb_dict)

            if status == "done":
                print(f"[{_ts()}] 任務 {job_id} 轉錄成功。")
                return status_data.get("result_files", [])
                
            elif status == "error":
                err_detail = status_data.get("error", "未知的後端錯誤")
                print(f"[{_ts()}] 任務 {job_id} 失敗：\n{err_detail}")
                raise RuntimeError(f"後端轉錄失敗：{message}")
                
            time.sleep(3)
            
        except requests.exceptions.RequestException as ree:
            error_count += 1
            print(f"[{_ts()}] 輪詢連線異常 ({error_count}/{max_errors}): {ree}")
            if error_count >= max_errors:
                raise RuntimeError(f"無法連線至 whisper-service。錯誤: {ree}")
            time.sleep(3)
        except Exception as e:
            if "後端轉錄失敗" in str(e) or "無法連線" in str(e):
                raise e
            error_count += 1
            print(f"[{_ts()}] 輪詢發生錯誤 ({error_count}/{max_errors}): {e}")
            if error_count >= max_errors:
                raise e
            time.sleep(3)
