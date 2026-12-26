import glob
import os
import stat

from app.utils.log import append_log


_AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".mp4")
_TRANSCRIPT_EXTS = (".txt", ".json")
_TRANSCRIPT_DIRNAME = "逐字稿"
# 所有已知的逐字稿來源標籤（新格式）+ 向後相容的舊格式
_TRANSCRIPT_TAGS = (
    # 新格式（統一命名規格）
    "_truth",
    "_whisperlarge-v3",
    "_whisperlarge-v2",
    "_whisperlarge-v1",
    "_whisperlarge",
    "_whispermedium",
    "_whispersmall",
    "_whispertiny",
    "_whisperbase",
    "_fasterwhisper",
    "_whisperazureapi",
    "_breeze",
    "_asr",
    # 向後相容：舊格式
    "_transcript_openaiwhisper_medium",
    "_transcript_openaiwhisper_large",
    "_transcript_openaiwhisper_small",
    "_transcript_openaiwhisper_tiny",
)


def _make_writable(path: str):
    try:
        mode = os.stat(path).st_mode
        os.chmod(path, mode | stat.S_IWRITE)
    except Exception:
        pass


def _safe_remove(path: str, *, log_id: str) -> bool:
    try:
        if path and os.path.isfile(path):
            _make_writable(path)
            os.remove(path)
            append_log(log_id, f"刪除檔案：{path}")
            return True
        return False
    except PermissionError as e:
        append_log(log_id, f"刪除失敗（PermissionError）：{path} -> {e}")
        return False
    except Exception as e:
        append_log(log_id, f"刪除失敗（Exception）：{path} -> {e}")
        return False

def _audio_variant_stem(path: str) -> str:
    name = os.path.basename(path or "")
    stem, _ = os.path.splitext(name)
    return stem

def transcript_stem_to_audio_id(stem: str) -> str:
    """從逐字稿 stem 還原音檔主檔名（去掉來源標籤）。新舊格式皆支援。"""
    for tag in _TRANSCRIPT_TAGS:
        if stem.endswith(tag):
            return stem[: -len(tag)]
    # dynamic fallback for _whisper{model_size} suffixes
    import re as _re
    _m_whisper = _re.search(r'_whisper[a-zA-Z0-9\-]+$', stem)
    if _m_whisper:
        return stem[:_m_whisper.start()]
    # fallback：舊格式 _transcript_openaiwhisper_{任意} 的通用處理
    _m = _re.search(r'_transcript_openaiwhisper_\w+$', stem)
    if _m:
        return stem[:_m.start()]
    return stem


def _transcript_variant_stem(path: str) -> str:
    name = os.path.basename(path or "")
    stem, _ = os.path.splitext(name)
    return transcript_stem_to_audio_id(stem)


def _transcript_dirs(project_folder: str) -> list[str]:
    transcript_folder = os.path.join(project_folder, _TRANSCRIPT_DIRNAME)
    if os.path.isdir(transcript_folder):
        return [project_folder, transcript_folder]
    return [project_folder]


def reconcile_project_media_state(project_folder: str, confirmed_audio_paths: list[str], *, log_id: str) -> dict:
    """
    Keep only the currently confirmed audio files and transcripts that still
    belong to those audio files.
    """
    if not project_folder or not os.path.isdir(project_folder):
        append_log(log_id, f"媒體對齊失敗：找不到專案資料夾 {project_folder}")
        return {
            "audio_paths": confirmed_audio_paths or [],
            "transcript_paths": [],
            "covered_audio_basenames": set(),
        }

    confirmed_audio_paths = confirmed_audio_paths or []
    confirmed_audio_names = {
        os.path.basename(path) for path in confirmed_audio_paths if path
    }
    confirmed_audio_stems = {
        _audio_variant_stem(path) for path in confirmed_audio_paths if path
    }

    removed_audio = 0
    for ext in _AUDIO_EXTS:
        for path in glob.glob(os.path.join(project_folder, f"*{ext}")):
            if os.path.basename(path) not in confirmed_audio_names:
                if _safe_remove(path, log_id=log_id):
                    removed_audio += 1

    transcript_paths = []
    covered_audio_basenames = set()
    removed_transcripts = 0
    for folder in _transcript_dirs(project_folder):
        if not os.path.isdir(folder):
            continue
        for ext in _TRANSCRIPT_EXTS:
            for path in glob.glob(os.path.join(folder, f"*{ext}")):
                if os.path.basename(path) == "meta.json":
                    continue
                transcript_stem = _transcript_variant_stem(path)
                if transcript_stem in confirmed_audio_stems:
                    transcript_paths.append(path)
                    covered_audio_basenames.add(transcript_stem)
                else:
                    if _safe_remove(path, log_id=log_id):
                        removed_transcripts += 1

    if removed_audio or removed_transcripts:
        append_log(
            log_id,
            f"媒體對齊完成：移除 {removed_audio} 個舊音檔、{removed_transcripts} 個不相符逐字稿",
        )
    else:
        append_log(log_id, "媒體對齊完成：目前資料夾內容已是最新狀態")

    return {
        "audio_paths": confirmed_audio_paths,
        "transcript_paths": sorted(set(transcript_paths)),
        "covered_audio_basenames": covered_audio_basenames,
    }


def reconcile_project_transcript_state(project_folder: str, confirmed_transcript_paths: list[str], *, log_id: str) -> dict:
    """
    Keep only the currently confirmed transcripts and the audio files that still
    belong to those transcripts.
    """
    if not project_folder or not os.path.isdir(project_folder):
        append_log(log_id, f"找不到專案資料夾：{project_folder}")
        return {
            "audio_paths": [],
            "transcript_paths": confirmed_transcript_paths or [],
            "covered_audio_basenames": set(),
        }

    confirmed_transcript_paths = confirmed_transcript_paths or []
    confirmed_transcript_names = {
        os.path.basename(path) for path in confirmed_transcript_paths if path
    }
    confirmed_transcript_stems = {
        _transcript_variant_stem(path) for path in confirmed_transcript_paths if path
    }

    removed_transcripts = 0
    for folder in _transcript_dirs(project_folder):
        if not os.path.isdir(folder):
            continue
        for ext in _TRANSCRIPT_EXTS:
            for path in glob.glob(os.path.join(folder, f"*{ext}")):
                if os.path.basename(path) == "meta.json":
                    continue
                transcript_stem = _transcript_variant_stem(path)
                keep_txt = (
                    path.endswith(".txt")
                    and os.path.basename(path) in confirmed_transcript_names
                )
                keep_json = (
                    path.endswith(".json")
                    and transcript_stem in confirmed_transcript_stems
                )
                if not (keep_txt or keep_json):
                    if _safe_remove(path, log_id=log_id):
                        removed_transcripts += 1

    retained_audio_paths = []
    removed_audio = 0
    for ext in _AUDIO_EXTS:
        for path in glob.glob(os.path.join(project_folder, f"*{ext}")):
            if _audio_variant_stem(path) in confirmed_transcript_stems:
                retained_audio_paths.append(path)
            else:
                if _safe_remove(path, log_id=log_id):
                    removed_audio += 1

    if removed_audio or removed_transcripts:
        append_log(
            log_id,
            f"逐字稿對齊完成：移除 {removed_transcripts} 個舊逐字稿、{removed_audio} 個不相符音檔",
        )
    else:
        append_log(log_id, "逐字稿對齊完成：目前資料夾內容已是最新狀態")

    return {
        "audio_paths": sorted(set(retained_audio_paths)),
        "transcript_paths": sorted(set(confirmed_transcript_paths)),
        "covered_audio_basenames": confirmed_transcript_stems,
    }
