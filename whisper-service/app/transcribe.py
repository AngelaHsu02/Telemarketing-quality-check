"""音檔轉逐字稿模組（地端 Whisper 模型）
USE_GCS=false → 直接讀本機音檔，輸出到本機
USE_GCS=true  → 從 GCS 讀取，輸出到 GCS
"""
import os
import time
import threading
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from opencc import OpenCC
from app.utils.config import WHISPER_MODEL_SIZE

_TW_TZ = ZoneInfo("Asia/Taipei")


def _now_tw() -> datetime:
    return datetime.now(_TW_TZ)


def _ts() -> str:
    return _now_tw().strftime("%Y-%m-%d %H:%M:%S%z")


# ── vendor ffmpeg（若存在則優先使用，免除每台電腦自行安裝的需求）──
_this_dir   = os.path.dirname(os.path.abspath(__file__))
_base_dir   = os.path.dirname(_this_dir)   # app -> project root
_ffmpeg_bin = os.path.join(_base_dir, "vendor", "ffmpeg-master-latest-win64-gpl", "bin")
_ffmpeg     = os.path.join(_ffmpeg_bin, "ffmpeg.exe")
_ffprobe    = os.path.join(_ffmpeg_bin, "ffprobe.exe")
if os.name == "nt" and os.path.isfile(_ffmpeg):
    from pydub import AudioSegment as _AS_cfg
    _AS_cfg.converter = _ffmpeg
    _AS_cfg.ffprobe   = _ffprobe
    os.environ["PATH"] = _ffmpeg_bin + os.pathsep + os.environ.get("PATH", "")

cc = OpenCC('s2t')  # 簡體轉繁體

# ── 全域排隊鎖：確保同一時間只有一個任務在使用 GPU ──
_whisper_lock = threading.RLock()

# ── 全域佇列清單 ──
_queue_lock = threading.Lock()
_queue_cv = threading.Condition(_queue_lock)
_queue_list = []

WHISPER_GPU_INDEX = os.getenv("WHISPER_GPU_INDEX", "0")
WHISPER_MIN_FREE_VRAM_GB = float(os.getenv("WHISPER_MIN_FREE_VRAM_GB", "9"))
WHISPER_VRAM_WAIT_TIMEOUT_SEC = int(os.getenv("WHISPER_VRAM_WAIT_TIMEOUT_SEC", "600"))
WHISPER_VRAM_POLL_SEC = int(os.getenv("WHISPER_VRAM_POLL_SEC", "10"))


def get_free_vram_info() -> dict | None:
    """Return GPU memory info in GiB. Prefer NVML/nvidia-smi, fallback to torch."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(int(WHISPER_GPU_INDEX))
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {
            "source": "nvml",
            "free_gb": info.free / 1024**3,
            "total_gb": info.total / 1024**3,
            "used_gb": info.used / 1024**3,
        }
    except Exception:
        pass

    try:
        import subprocess
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={WHISPER_GPU_INDEX}",
                "--query-gpu=memory.free,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip().splitlines()[0]
        free_mib, total_mib, used_mib = [float(x.strip()) for x in out.split(",")]
        return {
            "source": "nvidia-smi",
            "free_gb": free_mib / 1024,
            "total_gb": total_mib / 1024,
            "used_gb": used_mib / 1024,
        }
    except Exception:
        pass

    try:
        import torch
        if not torch.cuda.is_available():
            return None
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "source": "torch",
            "free_gb": free_bytes / 1024**3,
            "total_gb": total_bytes / 1024**3,
            "used_gb": (total_bytes - free_bytes) / 1024**3,
        }
    except Exception as e:
        print(f"[{_ts()}] Unable to read GPU memory info: {e}")
        return None


def wait_for_free_vram(
    min_free_gb: float = WHISPER_MIN_FREE_VRAM_GB,
    timeout_sec: int = WHISPER_VRAM_WAIT_TIMEOUT_SEC,
    poll_sec: int = WHISPER_VRAM_POLL_SEC,
    status_callback=None,
):
    started = time.time()
    while True:
        info = get_free_vram_info()
        if info is None:
            if status_callback:
                status_callback({"state": "unknown", "message": "Unable to read GPU memory info"})
            return

        free_gb = info["free_gb"]
        if free_gb >= min_free_gb:
            msg = (
                f"Whisper VRAM check passed: free={free_gb:.2f} GB / "
                f"total={info['total_gb']:.2f} GB, required>={min_free_gb:.2f} GB"
            )
            print(f"[{_ts()}] {msg}")
            if status_callback:
                status_callback({"state": "ready", "message": msg, **info})
            return

        elapsed = time.time() - started
        remaining = max(0, timeout_sec - elapsed)
        msg = (
            f"Whisper waiting for VRAM: free={free_gb:.2f} GB / "
            f"total={info['total_gb']:.2f} GB, required>={min_free_gb:.2f} GB, "
            f"remaining_wait={remaining:.0f}s"
        )
        print(f"[{_ts()}] {msg}")
        if status_callback:
            status_callback({
                "state": "waiting",
                "message": msg,
                "elapsed_sec": elapsed,
                "remaining_sec": remaining,
                "required_gb": min_free_gb,
                **info,
            })

        if elapsed >= timeout_sec:
            raise RuntimeError(
                "Whisper cannot start because free GPU VRAM is insufficient. "
                f"free={free_gb:.2f} GB / total={info['total_gb']:.2f} GB, "
                f"required>={min_free_gb:.2f} GB, waited={elapsed:.0f}s."
            )

        time.sleep(max(1, poll_sec))


def release_model():
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"[{_ts()}] Whisper model released: allocated={allocated:.2f} GB reserved={reserved:.2f} GB")
    except Exception as e:
        print(f"[{_ts()}] Unable to release Whisper model cleanly: {e}")


def register_job(job_id: str, file_infos: list):
    """任務加入佇列（開始等待前呼叫）"""
    with _queue_cv:
        _queue_list.append({"job_id": job_id, "files": file_infos})


def unregister_job(job_id: str):
    """任務從佇列移除（轉錄全部完成後呼叫）"""
    with _queue_cv:
        for i, item in enumerate(_queue_list):
            if item["job_id"] == job_id:
                _queue_list.pop(i)
                _queue_cv.notify_all()
                break


def get_queue_snapshot() -> list:
    """回傳目前佇列的快照（淺拷貝），供 UI 讀取"""
    with _queue_lock:
        return list(_queue_list)


def get_jobs_ahead(job_id: str) -> list:
    """Return the queued jobs ahead of the given job id."""
    with _queue_lock:
        for i, item in enumerate(_queue_list):
            if item["job_id"] == job_id:
                return list(_queue_list[:i])
        return list(_queue_list)


def wait_for_job_turn(job_id: str):
    """Block until the given job reaches the front of the queue."""
    with _queue_cv:
        while _queue_list and _queue_list[0]["job_id"] != job_id:
            _queue_cv.wait()


def is_lock_busy() -> bool:
    """非阻塞查詢：若已有人佔用 GPU 鎖則回傳 True"""
    acquired = _whisper_lock.acquire(blocking=False)
    if acquired:
        _whisper_lock.release()
        return False
    return True


def get_model(model_name: str = WHISPER_MODEL_SIZE):
    import torch
    import whisper
    print("Torch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version:", torch.version.cuda)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 優先使用 vendor 目錄內的本機模型檔，避免網路下載
    _vendor_pt = os.path.join(_base_dir, "vendor", f"{model_name}.pt")
    if os.path.isfile(_vendor_pt):
        print(f"📦 Whisper 載入本機模型：{_vendor_pt}（使用 {device}）")
        model = whisper.load_model(_vendor_pt, device=device)
    else:
        print(f"📦 Whisper 載入模型：{model_name}（使用 {device}）")
        model = whisper.load_model(model_name, device=device)

    # 載入後清除 PyTorch 多餘的 CUDA cache，並印出實際佔用量
    if device == "cuda":
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved  = torch.cuda.memory_reserved()  / 1024**3
        print(f"🧠 Whisper 載入完成：allocated={allocated:.2f} GB，reserved={reserved:.2f} GB")

    return model, device


def format_custom_time(seconds: float) -> str:
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int((td.total_seconds() - total_seconds) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}.{millis:03}"


def transcribe_file(file_path, output_dir, model=None, model_size: str = WHISPER_MODEL_SIZE):
    """
    使用地端 Whisper 模型轉文字，輸出格式為 TXT + JSON。
    GCS 模式：file_path / output_dir 皆為 GCS 相對路徑。
    """
    import json
    import tempfile
    from app.utils.gcs import USE_GCS, path_join, write_text, write_json as gcs_write_json, read_bytes

    fname = file_path.split("/")[-1].split("\\")[-1]
    base_filename = os.path.splitext(fname)[0]
    suffix = f"_whisper{model_size}"           # 新命名規格：_whispermedium / _whisperlarge
    output_txt  = path_join(output_dir, f"{base_filename}{suffix}.txt")
    output_json = path_join(output_dir, f"{base_filename}{suffix}.json")

    print(f"[{_ts()}] ⏳ 開始轉錄：{fname}")
    _t0 = time.time()
    own_model = model is None

    with _whisper_lock:
        # ── 轉錄前先清除 CUDA cache，避免碎片化 OOM ──
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        if model is None:
            wait_for_free_vram()
            model, _ = get_model(model_size)

        if USE_GCS:
            # GCS 模式：下載到暫存檔後再轉錄
            audio_bytes = read_bytes(file_path)
            ext = fname.rsplit(".", 1)[-1].lower()
            with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            try:
                result = model.transcribe(tmp_path, language="zh", beam_size=1, best_of=1, condition_on_previous_text=False)
            finally:
                os.unlink(tmp_path)
        else:
            # 直接使用本地 Whisper 模型
            result = model.transcribe(file_path, language="zh", beam_size=1, best_of=1, condition_on_previous_text=False)

        # ── 轉錄完成後釋放 PyTorch 未使用的 CUDA cache ──
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved  = torch.cuda.memory_reserved()  / 1024**3
                print(f"[{_ts()}] 🧹 CUDA cache 已清除：allocated={allocated:.2f} GB，reserved={reserved:.2f} GB")
        except Exception:
            pass

    _elapsed = time.time() - _t0
    print(f"[{_ts()}] ✅ 轉錄完成：{fname}  elapsed={_elapsed:.1f}s")

    # ── 建立 TXT 內容 ──
    lines = [
        f"Timestamp: {_now_tw().strftime('%Y-%m-%d %H:%M:%S%z')}",
        f"Filename: {fname}",
        f"Detected Language: {result['language']}",
        f"Whisper Model: {model_size}",
        "",
    ]
    for seg in result["segments"]:
        start = format_custom_time(seg["start"])
        end   = format_custom_time(seg["end"])
        lines.append(f"[{start} -- {end}] {cc.convert(seg['text'].strip())}")
    txt_content = "\r\n".join(lines)

    # ── 建立 JSON 內容 ──
    json_data = {
        "id": base_filename,
        "source": f"{base_filename}{suffix}.txt",
        "segments": [],
        "metadata": {
            "created_at": _now_tw().isoformat(),
            "whisper_model": model_size,
            "original_line_count": len(result["segments"]),
        }
    }
    for idx, seg in enumerate(result["segments"], 1):
        start_sec = seg["start"]
        end_sec   = seg["end"]
        text      = cc.convert(seg["text"].strip())
        json_data["segments"].append({
            "sentence_id": idx,
            "raw_timestamp": f"[{format_custom_time(start_sec)} -- {format_custom_time(end_sec)}]",
            "start":  format_custom_time(start_sec),
            "end":    format_custom_time(end_sec),
            "start_seconds":    start_sec,
            "end_seconds":      end_sec,
            "duration_seconds": end_sec - start_sec,
            "speaker": None,
            "text": text,
        })

    # ── 寫入（雲地通用）──
    write_text(output_txt, txt_content)
    gcs_write_json(output_json, json_data)

    if own_model:
        model = None
        release_model()

    return output_txt, output_json


def transcribe_folder(
    input_folder: str,
    model=None,
    output_dir: str = None,
    model_size: str = WHISPER_MODEL_SIZE,
    include_exts=(".mp3", ".wav", ".mp4", ".m4a"),
    job_id: str = None,
    include_basenames: set = None,
):
    """批次轉文字（地端 Whisper 模型）"""
    import uuid
    from app.utils.gcs import USE_GCS, list_paths

    if output_dir is None:
        output_dir = input_folder
    if job_id is None:
        job_id = str(uuid.uuid4())

    targets = []
    if USE_GCS:
        all_paths = list_paths(input_folder)
        targets = sorted([p for p in all_paths if any(p.lower().endswith(ext) for ext in include_exts)])
    else:
        for root, _, files in os.walk(input_folder):
            for f in files:
                if any(f.lower().endswith(ext) for ext in include_exts):
                    targets.append(os.path.join(root, f))
        targets = sorted(targets)

    if include_basenames:
        targets = [
            p for p in targets
            if os.path.splitext(p.split("/")[-1].split("\\")[-1])[0] in include_basenames
        ]

    file_infos = []
    for p in targets:
        fname = p.split("/")[-1].split("\\")[-1]
        _dur = 0.0
        try:
            from pydub import AudioSegment as _AS
            from io import BytesIO
            if USE_GCS:
                from app.utils.gcs import read_bytes as _rb
                _b = _rb(p)
            else:
                _b = open(p, "rb").read()
            _ext = os.path.splitext(fname)[1].lower().lstrip(".")
            _seg = _AS.from_file(BytesIO(_b), format=_ext)
            _dur = len(_seg) / 1000.0
        except Exception:
            pass
        file_infos.append({"name": fname, "duration_sec": _dur})
    register_job(job_id, file_infos)
    print(f"[{_ts()}] 📋 任務 {job_id} 加入佇列，共 {len(file_infos)} 個音檔")

    produced = []
    try:
        for p in targets:
            fname = p.split("/")[-1].split("\\")[-1]
            print(f"[{_ts()}] 開始轉 {fname} 成文字")
            try:
                out_txt, out_json = transcribe_file(p, output_dir, model=model, model_size=model_size)
                produced.extend([out_txt, out_json])
                print(f"[{_ts()}] 完成逐字稿路徑 {out_txt}")
                print(f"[{_ts()}] 完成 JSON 路徑 {out_json}")
            except Exception as e:
                print(f"[{_ts()}] ❌ 轉文字失敗：{fname}，錯誤：{e}")
        print(f"[{_ts()}] ✅ 轉文字結束，成功 {len(produced)//2} 個，輸出到資料夾：{output_dir}")
    finally:
        unregister_job(job_id)
        print(f"[{_ts()}] 📋 任務 {job_id} 已從佇列移除")

    return produced


def transcribe_folder_fifo(
    input_folder: str,
    model=None,
    output_dir: str = None,
    model_size: str = WHISPER_MODEL_SIZE,
    include_exts=(".mp3", ".wav", ".mp4", ".m4a"),
    job_id: str = None,
    include_basenames: set = None,
    status_callback=None,
    user_split: bool = False,
):
    """FIFO job-level transcription: finish the whole queued job before the next one starts."""
    import uuid
    from app.utils.gcs import USE_GCS, list_paths

    if output_dir is None:
        output_dir = input_folder
    if job_id is None:
        job_id = str(uuid.uuid4())

    produced_wavs = []
    if user_split:
        if status_callback:
            status_callback({"state": "waiting", "message": "正在執行左右聲道切分與降噪 VAD 前處理..."})
        from app.split import split_folder
        produced_wavs = split_folder(input_folder)

    targets = []
    if USE_GCS:
        all_paths = list_paths(input_folder)
        targets = sorted([p for p in all_paths if any(p.lower().endswith(ext) for ext in include_exts)])
    else:
        for root, _, files in os.walk(input_folder):
            for f in files:
                if any(f.lower().endswith(ext) for ext in include_exts):
                    targets.append(os.path.join(root, f))
        targets = sorted(targets)

    if include_basenames:
        targets = [
            p for p in targets
            if os.path.splitext(p.split("/")[-1].split("\\")[-1])[0] in include_basenames
        ]

    file_infos = []
    for p in targets:
        fname = p.split("/")[-1].split("\\")[-1]
        dur_sec = 0.0
        try:
            from pydub import AudioSegment as _AS
            from io import BytesIO
            if USE_GCS:
                from app.utils.gcs import read_bytes as _rb
                audio_bytes = _rb(p)
            else:
                audio_bytes = open(p, "rb").read()
            ext = os.path.splitext(fname)[1].lower().lstrip(".")
            seg = _AS.from_file(BytesIO(audio_bytes), format=ext)
            dur_sec = len(seg) / 1000.0
        except Exception:
            pass
        file_infos.append({"name": fname, "duration_sec": dur_sec})

    register_job(job_id, file_infos)
    print(f"[{_ts()}] 📋 任務 {job_id} 加入佇列，共 {len(file_infos)} 個音檔")
    if status_callback:
        status_callback({"state": "queued", "message": "已排入佇列，等待輪到本任務..."})

    produced = []
    loaded_model = model
    loaded_here = False
    try:
        wait_for_job_turn(job_id)
        with _whisper_lock:
            if loaded_model is None:
                if status_callback:
                    status_callback({"state": "waiting_vram", "message": "偵測可用 VRAM 中..."})
                wait_for_free_vram(status_callback=status_callback)
                if status_callback:
                    status_callback({"state": "loading", "message": "正在載入 Whisper 模型..."})
                loaded_model, _ = get_model(model_size)
                loaded_here = True
                if status_callback:
                    status_callback({"state": "loaded", "message": "Whisper 模型已成功載入"})

            for idx, p in enumerate(targets, 1):
                fname = p.split("/")[-1].split("\\")[-1]
                print(f"[{_ts()}] 開始轉 {fname} 成文字")
                if status_callback:
                    status_callback({
                        "state": "transcribing",
                        "message": f"正在轉錄：{fname} ({idx}/{len(targets)})",
                        "file": fname,
                        "progress": f"{idx}/{len(targets)}"
                    })
                try:
                    out_txt, out_json = transcribe_file(p, output_dir, model=loaded_model, model_size=model_size)
                    produced.extend([out_txt, out_json])
                    print(f"[{_ts()}] 完成逐字稿路徑 {out_txt}")
                    print(f"[{_ts()}] 完成 JSON 路徑 {out_json}")
                except Exception as e:
                    print(f"[{_ts()}] ❌ 轉文字失敗：{fname}，錯誤：{e}")
            print(f"[{_ts()}] ✅ 轉文字結束，成功 {len(produced)//2} 個，輸出到資料夾：{output_dir}")
    finally:
        if loaded_here:
            loaded_model = None
            release_model()
        unregister_job(job_id)
        print(f"[{_ts()}] 📋 任務 {job_id} 已從佇列移除")

    return produced_wavs + produced
