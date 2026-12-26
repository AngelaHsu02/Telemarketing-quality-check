import os
import json
import streamlit as st

# load_history.py is at app/utils/load_history.py
# go up 3 levels to reach project root
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(_THIS_DIR)), "data")

UNIT_CODE_TO_NAME = {
    "1": "服務中心",
    "2": "智能客服中心",
    "3": "直效行銷部",
    "4": "未知",
}

def parse_unit_from_acceptance_id(acceptance_id: str, fallback: str = "未知") -> str:
    """從受理編號解析單位代碼，回傳單位中文名；支援 _c 結尾的 clone 專案。"""
    try:
        parts = str(acceptance_id).split("_")
        code = parts[-2] if parts[-1] == "c" else parts[-1]
        return UNIT_CODE_TO_NAME.get(code, fallback)
    except Exception:
        return fallback

def parse_code_from_acceptance_id(acceptance_id: str, fallback: str = "未知") -> str:
    """從受理編號解析單位代碼；支援 _c 結尾的 clone 專案。"""
    try:
        parts = str(acceptance_id).split("_")
        return parts[-2] if parts[-1] == "c" else parts[-1]
    except Exception:
        return fallback


def load_history_from_logs(logs_dir=_DEFAULT_LOGS_DIR):
    from app.utils.gcs import USE_GCS
    if USE_GCS:
        return _load_history_gcs()
    return _load_history_local(logs_dir)


def _load_history_gcs():
    from app.utils.gcs import list_paths, read_meta as _gcs_read_meta

    all_paths = list_paths("data/")

    # 找出所有 acceptance_id（data/{acc_id}/... 的第二層）
    folder_set = set()
    for p in all_paths:
        parts = p.split("/")
        if len(parts) >= 3:
            folder_set.add(parts[1])

    history = []
    for acc_id in sorted(folder_set, reverse=True):
        folder = f"data/{acc_id}"
        try:
            meta = _gcs_read_meta(folder)
        except Exception:
            meta = {}

        employee_id      = meta.get("employee_id", "unknown")
        acceptance_id    = meta.get("acceptance_id", acc_id)
        split_mode       = meta.get("use_speaker_split", "unknown")
        qa_audioitem_path = meta.get("qa_audioitem_path", "")
        qa_question_path  = meta.get("qa_question_path", "")
        transcript_source = meta.get("transcript_source", "")

        folder_paths = [p for p in all_paths if p.startswith(folder + "/")]

        audio_paths = [p for p in folder_paths if p.lower().endswith((".mp3", ".wav"))]
        transcript_paths = [
            p for p in folder_paths
            if p.endswith((".txt", ".json"))
            and "/qa_results/" not in p and "/qa_config/" not in p
        ]
        keyword_path = next(
            (p for p in folder_paths
             if "keyword" in p.split("/")[-1] and p.endswith((".xlsx", ".csv"))),
            None
        )
        result_path = next(
            (p for p in folder_paths
             if "比對結果" in p.split("/")[-1] and p.endswith((".xlsx", ".csv"))),
            None
        )
        qa_xlsx = [
            p for p in folder_paths
            if "/qa_results/" in p
            and p.split("/")[-1].startswith("質檢結果_")
            and p.endswith(".xlsx")
        ]
        qa_result_path = sorted(qa_xlsx, reverse=True)[0] if qa_xlsx else None

        unit_name = parse_unit_from_acceptance_id(acceptance_id, fallback="未知")
        unit_code = str(parse_code_from_acceptance_id(acceptance_id, fallback="4"))

        history.append({
            "專案預覽":     folder,
            "受理編號":     acceptance_id,
            "受理單位":     unit_name,
            "受理單位代碼": unit_code,
            "員工編號":     employee_id,
            "切角色模式":   split_mode,
            "音檔路徑清單":  audio_paths,
            "逐字稿路徑清單": transcript_paths,
            "關鍵字路徑":   keyword_path,
            "比對結果路徑": result_path,
            "題組路徑清單": [p for p in [qa_audioitem_path, qa_question_path] if p],
            "質檢結果路徑": qa_result_path,
            "逐字稿來源":   transcript_source,
        })

    return history


def _load_history_local(logs_dir):
    history = []

    if not os.path.exists(logs_dir):
        return []

    for folder in sorted(os.listdir(logs_dir), reverse=True):
        folder_path = os.path.join(logs_dir, folder)

        if os.path.isdir(folder_path):
            employee_id = "unknown"
            acceptance_id = folder
            split_mode = False
            qa_audioitem_path = ""
            qa_question_path  = ""
            transcript_source = ""

            try:
                meta_path = os.path.join(folder_path, "meta.json")
                if os.path.exists(meta_path):
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        employee_id = meta.get("employee_id", "unknown")
                        acceptance_id = meta.get("acceptance_id", acceptance_id)
                        split_mode = meta.get("use_speaker_split", "unknown")
                        qa_audioitem_path = meta.get("qa_audioitem_path", "")
                        qa_question_path  = meta.get("qa_question_path", "")
                        transcript_source = meta.get("transcript_source", "")
            except Exception as e:
                    print(f"❌ 無法讀取 {meta_path}: {e}")

            audio_paths = []
            transcript_paths = []
            keyword_path = None
            result_path = None
            qa_result_path = None

            for file in os.listdir(folder_path):
                full = os.path.join(folder_path, file)
                if file.endswith((".mp3", ".wav")):
                    audio_paths.append(full)
                elif file.endswith((".txt")):
                    transcript_paths.append(full)
                elif "keyword" in file and file.endswith((".xlsx", ".csv")):
                    keyword_path = full
                elif "比對結果" in file and file.endswith((".xlsx", ".csv")):
                    result_path = full

            transcript_folder = os.path.join(folder_path, "逐字稿")
            if os.path.exists(transcript_folder) and os.path.isdir(transcript_folder):
                for file in os.listdir(transcript_folder):
                    full = os.path.join(transcript_folder, file)
                    if file.endswith((".txt", ".json")):
                        transcript_paths.append(full)

            qa_results_folder = os.path.join(folder_path, "qa_results")
            if os.path.exists(qa_results_folder) and os.path.isdir(qa_results_folder):
                qa_xlsx_files = [
                    f for f in os.listdir(qa_results_folder)
                    if f.startswith("質檢結果_") and f.endswith(".xlsx")
                ]
                if qa_xlsx_files:
                    qa_xlsx_files.sort(reverse=True)
                    qa_result_path = os.path.join(qa_results_folder, qa_xlsx_files[0])

            unit_name = parse_unit_from_acceptance_id(acceptance_id, fallback="未知")
            unit_code = str(parse_code_from_acceptance_id(acceptance_id, fallback="4"))

            history.append({
                "專案預覽":     folder_path,
                "受理編號":     acceptance_id,
                "受理單位":     unit_name,
                "受理單位代碼": unit_code,
                "員工編號":     employee_id,
                "切角色模式":   split_mode,
                "音檔路徑清單":  audio_paths,
                "逐字稿路徑清單": transcript_paths,
                "關鍵字路徑":   keyword_path,
                "比對結果路徑": result_path,
                "題組路徑清單": [p for p in [qa_audioitem_path, qa_question_path] if p],
                "質檢結果路徑": qa_result_path,
                "逐字稿來源":   transcript_source,
            })

    return history
