import os
import logging
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger("azure-whisper")

WHISPER_API_KEY     = os.getenv("WHISPER_API_KEY", "")
WHISPER_API_VERSION = os.getenv("WHISPER_API_VERSION", "2024-06-01")
WHISPER_ENDPOINT    = os.getenv("WHISPER_ENDPOINT", "").rstrip("/")
WHISPER_DEPLOYMENT  = os.getenv("WHISPER_DEPLOYMENT", "whisper")

AUDIO_EXTENSIONS = (".mp3", ".wav", ".mp4", ".m4a", ".ogg", ".flac", ".webm")


def _seconds_to_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _transcribe_file(audio_path: str) -> tuple:
    """呼叫 Azure Whisper API，回傳 (segments, detected_language)。"""
    url = (
        f"{WHISPER_ENDPOINT}/openai/deployments/{WHISPER_DEPLOYMENT}"
        f"/audio/transcriptions?api-version={WHISPER_API_VERSION}"
    )
    headers = {"api-key": WHISPER_API_KEY}

    with open(audio_path, "rb") as f:
        files = {"file": (os.path.basename(audio_path), f)}
        data  = {"response_format": "verbose_json", "language": "zh"}
        resp  = requests.post(
            url, headers=headers, files=files, data=data,
            timeout=300, verify=False,
            proxies={"https": None, "http": None},  # 繞過公司 proxy，直連 Azure
        )

    resp.raise_for_status()
    result = resp.json()
    return result.get("segments", []), result.get("language", "zh")


def _build_txt(audio_path: str, segments: list, language: str) -> str:
    """將 Azure Whisper segments 組成與本地 Whisper 相同格式的 .txt 內容。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now_tw = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S%z")
    audio_basename = os.path.basename(audio_path)

    header = (
        f"Timestamp: {now_tw}\n"
        f"Filename: {audio_basename}\n"
        f"Detected Language: {language}\n"
        f"Whisper Model: {WHISPER_DEPLOYMENT}\n"
    )

    if segments:
        seg_lines = [
            f"[{_seconds_to_ts(seg['start'])} -- {_seconds_to_ts(seg['end'])}] {seg['text'].strip()}"
            for seg in segments
        ]
        return header + "\n" + "\n".join(seg_lines)

    return header


def transcribe_folder_azure(
    input_folder: str,
    output_dir: str = None,
    include_exts: tuple = AUDIO_EXTENSIONS,
    status_callback=None,
) -> list:
    """
    對 input_folder 內所有音檔呼叫 Azure Whisper，
    逐字稿儲存至 output_dir，回傳儲存路徑清單。
    """
    if output_dir is None:
        output_dir = os.path.join(input_folder, "逐字稿")
    os.makedirs(output_dir, exist_ok=True)

    audio_files = sorted([
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if os.path.splitext(f)[1].lower() in include_exts
    ])

    if not audio_files:
        logger.warning(f"No audio files found in {input_folder}")
        return []

    saved_paths = []
    total = len(audio_files)

    for i, audio_path in enumerate(audio_files):
        basename = os.path.splitext(os.path.basename(audio_path))[0]
        out_path = os.path.join(output_dir, f"{basename}.txt")

        if status_callback:
            status_callback({
                "state": "transcribing",
                "file": os.path.basename(audio_path),
                "progress": f"{i + 1}/{total}",
            })

        logger.info(f"Azure Whisper 轉錄：{audio_path}")
        segments, language = _transcribe_file(audio_path)
        transcript = _build_txt(audio_path, segments, language)

        with open(out_path, "w", encoding="utf-8") as fout:
            fout.write(transcript)

        # 同時產生 .json 供 AI 質檢與音檔預覽使用
        try:
            from app.qa.qa_agent import txt_to_json
            import json as _json
            json_path = os.path.splitext(out_path)[0] + ".json"
            jdata = txt_to_json(transcript.encode("utf-8"), os.path.basename(out_path))
            with open(json_path, "w", encoding="utf-8") as jout:
                jout.write(_json.dumps(jdata, ensure_ascii=False, indent=2))
            logger.info(f"JSON 儲存：{json_path}")
        except Exception as e:
            logger.warning(f"產生 JSON 失敗：{e}")

        saved_paths.append(out_path)
        logger.info(f"逐字稿儲存：{out_path}")

    return saved_paths
