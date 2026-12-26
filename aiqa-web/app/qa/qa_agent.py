"""
AI 質檢代理模組
從逐字稿 JSON 檔案執行 AI 質檢，產生質檢結果

主要功能：
1. 支援 Gemini、Gemma 和 Ollama (OSS) 三種 LLM 模型
2. 將逐字稿標註為四大類（核身、申辦細節、權利義務、親簽）
3. 動態載入題組並自動作答
4. 支援單檔和批次處理
"""

import json
import os
import re
import pathlib
import requests
import httpx
import urllib3
import google.generativeai as genai
from openai import AzureOpenAI
from dotenv import load_dotenv
from app.qa.load_question_sets import build_dynamic_qset
from app.utils.gcs import USE_GCS, path_join, read_json as gcs_read_json, write_json as gcs_write_json

load_dotenv()

# CHUNKED_QA_THRESHOLD_SECONDS = 480
CHUNKED_QA_CONTEXT_TOKENS = 1900  # Gemma3 max_length=3072；07-8692027251001161053427058 full_context上限：context 2261 字元（≈ 1884 tokens），prompt_tokens=2165 completion_tokens=620 total_tokens=2785

# ── 關閉 SSL 驗證 + 繞過公司 Proxy（與 transcribe.py 相同設定）──
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
_gpt_http = httpx.Client(
    verify=False,
    mounts={"https://": None, "http://": None},  # 直連，不走 Proxy
    timeout=httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=10.0),
)


# ==================== 模型類別 ====================

class AzureGPTModel:
    """Azure OpenAI GPT 模型封裝（金鑰從 .env 讀取）"""

    def __init__(self):
        self.client = AzureOpenAI(
            api_key=os.getenv("AZURE_API_KEY"),
            api_version=os.getenv("AZURE_API_VERSION"),
            azure_endpoint=os.getenv("AZURE_ENDPOINT"),
            http_client=_gpt_http,   # ✅ 繞過公司 Proxy
        )
        self.deployment = os.getenv("AZURE_DEPLOYMENT")

    def generate_content(self, prompt: str):
        """把 prompt 送出並回傳含 .text 的物件"""
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": "你是一位嚴謹的電訪作業品質檢核專家，僅使用繁體中文工作與溝通。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_completion_tokens=4096,   # ✅ 新版 API 用 max_completion_tokens
            )
            content = response.choices[0].message.content or ""
            return AzureGPTResponse(content)
        except Exception as e:
            print(f"AzureGPT API 調用錯誤: {e}")
            return AzureGPTResponse("")


class AzureGPTResponse:
    """統一介面的 response 物件"""
    def __init__(self, text: str):
        self.text = text


class GemmaModel:
    """部門 VLLM 模型封裝"""

    def __init__(self, api_url: str, model_name: str, temperature: float = 0):
        self.api_url = api_url
        self.model_name = model_name
        self.temperature = temperature

    def generate_content(self, prompt: str):
        """把 prompt 包裝成 messages 格式"""
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "你是一位嚴謹的電訪作業品質檢核專家，僅使用繁體中文工作與溝通。"},
                {"role": "user", "content": prompt}
            ],
            "temperature": self.temperature,
            "stream": False
        }

        headers = {
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(self.api_url, json=payload, headers=headers, timeout=300)
            response.raise_for_status()

            if response.status_code != 200:
                print(f"[ERROR] HTTP 狀態碼: {response.status_code}")
                print(f"[ERROR] 回應內容: {response.text[:500]}")

            data = response.json()
            usage = data.get("usage") or {}
            if usage:
                print(
                    "[USAGE][Gemma] "
                    f"prompt_tokens={usage.get('prompt_tokens')} "
                    f"completion_tokens={usage.get('completion_tokens')} "
                    f"total_tokens={usage.get('total_tokens')}"
                )

            choices = data.get("choices", [])
            if not choices:
                return GemmaResponse("")

            finish_reason = choices[0].get("finish_reason")
            if usage:
                print(f"[USAGE][Gemma] finish_reason={finish_reason}")
                if str(finish_reason).lower() == "length":
                    print("[WARN][Gemma] finish_reason=length，回應可能被截斷")
            content = choices[0].get("message", {}).get("content", "")
            return GemmaResponse(content, usage=usage, finish_reason=finish_reason)

        except Exception as e:
            print(f"API 調用錯誤: {e}")
            return GemmaResponse("", error=str(e))


class GemmaResponse:
    """模擬 Gemini Response 物件"""
    def __init__(self, text: str, usage=None, finish_reason=None, error=None):
        self.text = text
        self.usage = usage or {}
        self.finish_reason = finish_reason
        self.error = error


class OllamaModel:
    """地端 Ollama 模型（使用 /api/generate 端點）"""

    def __init__(self, api_url: str, model_name: str):
        self.api_url = api_url
        self.model_name = model_name

    def generate_content(self, prompt: str):
        """把 prompt 送出並回傳統一格式的 Response 物件"""
        payload = {
            "model": self.model_name,
            "system": "你是一位嚴謹的電訪作業品質檢核專家，僅使用繁體中文工作與溝通。",
            "prompt": prompt,
            "stream": False
        }
        headers = {"Content-Type": "application/json"}

        try:
            response = requests.post(self.api_url, json=payload, headers=headers, timeout=300)
            response.raise_for_status()

            if response.status_code != 200:
                print(f"[ERROR] HTTP 狀態碼: {response.status_code}")
                print(f"[ERROR] 回應內容: {response.text[:500]}")

            data = response.json()
            print(f"[DEBUG] ✅ API 調用成功")
            # Ollama /api/generate 回傳欄位為 'response'（非 choices）
            content = data.get("response", "")
            return OllamaResponse(content)

        except Exception as e:
            print(f"API 調用錯誤: {e}")
            return OllamaResponse("")


class OllamaResponse:
    """模擬 Gemini Response 物件（供 Ollama 使用）"""
    def __init__(self, text: str):
        self.text = text


# ==================== 輔助函數 ====================


def txt_to_json(txt_bytes: bytes, fname: str) -> dict:
    """
    將 .txt 逐字稿轉成 QA 所需的 JSON schema。
    支援三種格式（自動偵測）：
      1. Whisper/Breeze：[HH:MM:SS.mmm -->? HH:MM:SS.mmm] 文字
      2. ASR 帶時間戳：  語者X:\nHH:MM:SS HH:MM:SS\n文字
      3. ASR 純文字：    語者X:\n文字（時間欄位全為 null）
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from app.utils.media_reconcile import transcript_stem_to_audio_id

    def _now_tw():
        return datetime.now(ZoneInfo("Asia/Taipei"))

    def _to_sec(t):
        parts = t.split(":")
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])

    def _fmt_ts(t):
        return t if "." in t else t + ".000"

    content = txt_bytes.decode("utf-8", errors="replace")
    lines = content.splitlines()

    whisper_model = "upload"
    for _l in lines[:10]:
        if _l.startswith("Whisper Model:"):
            whisper_model = _l.split(":", 1)[1].strip()
            break

    _stem = os.path.splitext(fname)[0]
    _base_id = transcript_stem_to_audio_id(_stem)
    segments = []

    # ── 格式 1：Whisper / Breeze ──
    _seg_pat = re.compile(r'^\[(\d+:\d+:\d+\.\d+)\s*-->?\s*(\d+:\d+:\d+\.\d+)\]\s*(.*)')
    for _l in lines:
        _m = _seg_pat.match(_l.strip())
        if _m:
            _s, _e, _txt = _m.group(1), _m.group(2), _m.group(3)
            segments.append({
                "sentence_id": len(segments) + 1,
                "raw_timestamp": f"[{_s} -- {_e}]",
                "start": _s, "end": _e,
                "start_seconds": _to_sec(_s),
                "end_seconds": _to_sec(_e),
                "duration_seconds": _to_sec(_e) - _to_sec(_s),
                "speaker": None, "text": _txt.strip(),
            })

    # ── 格式 2：ASR 帶時間戳（語者/時間/文字 三行一組）──
    if not segments:
        _ts_pat = re.compile(r'^(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?)\s+(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?)$')
        _sp_pat = re.compile(r'^.+[:：]\s*$')
        i = 0
        while i < len(lines):
            _tm = _ts_pat.match(lines[i].strip())
            if _tm:
                _s, _e = _fmt_ts(_tm.group(1)), _fmt_ts(_tm.group(2))
                _text_parts, j = [], i + 1
                while j < len(lines):
                    nx = lines[j].strip()
                    if not nx or _ts_pat.match(nx) or _sp_pat.match(nx):
                        break
                    _text_parts.append(nx)
                    j += 1
                _txt = " ".join(_text_parts).strip()
                if _txt:
                    _speaker = None
                    for k in range(i - 1, max(i - 5, -1), -1):
                        _prev = lines[k].strip()
                        if _prev and _sp_pat.match(_prev):
                            _speaker = _prev.rstrip("：:").strip()
                            break
                    segments.append({
                        "sentence_id": len(segments) + 1,
                        "raw_timestamp": f"[{_s} -- {_e}]",
                        "start": _s, "end": _e,
                        "start_seconds": _to_sec(_s),
                        "end_seconds": _to_sec(_e),
                        "duration_seconds": _to_sec(_e) - _to_sec(_s),
                        "speaker": _speaker, "text": _txt,
                    })
            i += 1

    # ── 格式 3：ASR 純文字（無時間戳）──
    if not segments:
        _sp_pat2 = re.compile(r'^.+[:：]\s*$')
        _skip_pat = re.compile(r'^(日期|出席者|會議記錄|Timestamp|Filename)[:：]')
        i = 0
        while i < len(lines):
            _line = lines[i].strip()
            if _sp_pat2.match(_line) and not _skip_pat.match(_line):
                _speaker = _line.rstrip("：:").strip()
                _text_parts, j = [], i + 1
                while j < len(lines):
                    nx = lines[j].strip()
                    if not nx or _sp_pat2.match(nx):
                        break
                    _text_parts.append(nx)
                    j += 1
                _txt = " ".join(_text_parts).strip()
                if _txt:
                    segments.append({
                        "sentence_id": len(segments) + 1,
                        "raw_timestamp": None,
                        "start": None, "end": None,
                        "start_seconds": None, "end_seconds": None,
                        "duration_seconds": None,
                        "speaker": _speaker, "text": _txt,
                    })
            i += 1

    return {
        "id": _base_id, "source": fname, "segments": segments,
        "metadata": {
            "created_at": _now_tw().isoformat(),
            "whisper_model": whisper_model,
            "original_line_count": len(segments),
        }
    }



def extract_json(text):
    """從文字中提取 JSON"""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    try:
        return json.loads(text)
    except Exception:
        return {}


def compact_label_sections(label_data: dict, tid: str = "") -> dict:
    """解析 model 輸出，統一轉成 {id, sections: {類別: ["1","3",...]}}
    支援三種格式：
      1. 新格式（CSV字串）: {"核身": "1,3,5", ...}
      2. sentid dict list:  {"sections": {"核身": [{"sentid":"1"}, ...]}}
      3. 純數字 list:       {"sections": {"核身": [1, 3, 5, ...]}}
    """
    result = {
        "id": label_data.get("id") or tid,
        "sections": {}
    }
    categories = ["核身", "申辦細節", "權利義務", "親簽"]

    for cat in categories:
        ids = []
        # 優先：頂層 CSV 字串格式（新格式）
        top_val = label_data.get(cat)
        sections_val = label_data.get("sections", {}).get(cat) if isinstance(label_data.get("sections"), dict) else None
        val = top_val if top_val is not None else sections_val

        if isinstance(val, str):
            # "1,3,5" → ["1","3","5"]
            ids = [v.strip() for v in val.split(",") if v.strip().lstrip("-").isdigit()]
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    sid = str(item.get("sentid") or item.get("sentence_id") or "").strip()
                elif isinstance(item, (int, str)):
                    sid = str(item).strip()
                else:
                    continue
                if sid:
                    ids.append(sid)

        result["sections"][cat] = ids

    return result


def enrich_evidence(result_obj, seg_index):
    """補充 evidence 的 raw_timestamp 和 text"""
    for item in result_obj.get("acquired_answer", []):
        new_ev = []
        for ev in item.get("evidence", []):
            # 處理不同格式的 evidence
            if isinstance(ev, dict):
                # 相容 sentid（新）與 sentence_id（舊）
                sid_str = str(ev.get("sentid") or ev.get("sentence_id") or "").strip()
            elif isinstance(ev, (int, str)):
                sid_str = str(ev).strip()
            else:
                continue

            if not sid_str:
                continue
            try:
                sid_int = int(sid_str)
            except Exception:
                continue
            seg = seg_index.get(sid_int)
            if not seg:
                continue
            new_ev.append({
                "sentence_id": str(sid_int),
                "raw_timestamp": seg.get("raw_timestamp"),
                "text": seg.get("text")
            })
        item["evidence"] = new_ev
    return result_obj


def build_context(segments):
    """建立模型用的上下文（只含 sentence_id 與 text）"""
    lines = []
    for seg in segments:
        sid = seg.get("sentence_id")
        text = seg.get("text", "")
        lines.append(f"{sid}\t{text}")
    return "\n".join(lines)


def parse_timestamp_to_seconds(value):
    """Parse HH:MM:SS.mmm or MM:SS.mmm into seconds."""
    text = str(value or "").strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if len(parts) == 2:
            minutes, seconds = parts
            return int(minutes) * 60 + float(seconds)
    except Exception:
        return None
    return None


def transcript_end_seconds(segments):
    """Use the last segment end time as transcript duration."""
    for seg in reversed(segments or []):
        end_seconds = seg.get("end_seconds")
        if isinstance(end_seconds, (int, float)):
            return float(end_seconds)

        parsed = parse_timestamp_to_seconds(seg.get("end"))
        if parsed is not None:
            return parsed

        raw_timestamp = str(seg.get("raw_timestamp") or "")
        match = re.search(r"--\s*([0-9:.]+)\s*\]?$", raw_timestamp)
        if match:
            parsed = parse_timestamp_to_seconds(match.group(1))
            if parsed is not None:
                return parsed
    return 0.0


def parse_label_ids(label_data, category):
    """從 label 結果取出某類別的 sentence_id 清單。"""
    raw = label_data.get(category, "")
    if isinstance(raw, list):
        values = raw
    else:
        values = str(raw).split(",")

    ids = []
    for value in values:
        try:
            sid = int(str(value).strip())
        except Exception:
            continue
        if sid not in ids:
            ids.append(sid)
    return ids


def format_segments_for_prompt(segments):
    """將 segments 轉成模型用的 id TAB text。"""
    lines = []
    for seg in segments:
        sid = seg.get("sentence_id")
        text = seg.get("text", "")
        lines.append(f"{sid}\t{text}")
    return "\n".join(lines)


def build_evidence_windows(segments, matched_ids, window=3):
    """依 label 命中的句子建立前後文視窗，重疊視窗會合併。"""
    if not matched_ids:
        return []

    sid_to_pos = {}
    for pos, seg in enumerate(segments):
        try:
            sid_to_pos[int(seg.get("sentence_id"))] = pos
        except Exception:
            continue

    ranges = []
    for sid in matched_ids:
        if sid not in sid_to_pos:
            continue
        pos = sid_to_pos[sid]
        ranges.append((max(0, pos - window), min(len(segments) - 1, pos + window)))

    if not ranges:
        return []

    ranges.sort()
    merged = []
    for start, end in ranges:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    windows = []
    matched_set = set(matched_ids)
    for idx, (start, end) in enumerate(merged, 1):
        window_segments = segments[start:end + 1]
        window_ids = []
        source_ids = []
        for seg in window_segments:
            try:
                sid = int(seg.get("sentence_id"))
            except Exception:
                continue
            window_ids.append(sid)
            if sid in matched_set:
                source_ids.append(sid)

        windows.append({
            "evidence_id": f"E{idx}",
            "source_segment_ids": source_ids,
            "window_segment_ids": window_ids,
            "text": format_segments_for_prompt(window_segments),
        })
    return windows


def infer_question_keywords(question_category, question_text):
    text = f"{question_category} {question_text}"
    rules = [
        (["身分證", "身份證", "字號", "證號"], ["身分證", "身份證", "字號", "證號", "證件"]),
        (["生日", "出生"], ["生日", "出生", "民國", "年月日"]),
        (["地址", "住址"], ["地址", "住址", "戶籍", "通訊", "居住"]),
        (["親簽", "簽名"], ["親簽", "簽名", "本人簽", "申請書", "申請文件", "文件"]),
    ]
    for triggers, keywords in rules:
        if any(trigger in text for trigger in triggers):
            return keywords
    return []


def filter_ids_by_question_keywords(segments, matched_ids, question_category, question_text, scan_window=1):
    """在大類 label 內，再依題目關鍵字縮小 evidence 範圍。"""
    keywords = infer_question_keywords(question_category, question_text)
    if not keywords:
        return matched_ids, keywords

    sid_to_pos = {}
    for pos, seg in enumerate(segments):
        try:
            sid_to_pos[int(seg.get("sentence_id"))] = pos
        except Exception:
            continue

    matched_set = set(matched_ids)
    selected = []
    for sid in matched_ids:
        if sid not in sid_to_pos:
            continue
        pos = sid_to_pos[sid]
        start = max(0, pos - scan_window)
        end = min(len(segments) - 1, pos + scan_window)
        nearby_text = "".join(str(segments[i].get("text", "")) for i in range(start, end + 1))
        if any(keyword in nearby_text for keyword in keywords):
            for i in range(start, end + 1):
                try:
                    nearby_sid = int(segments[i].get("sentence_id"))
                except Exception:
                    continue
                if nearby_sid in matched_set and nearby_sid not in selected:
                    selected.append(nearby_sid)

    return (selected or matched_ids), keywords


def chunk_evidence_windows(windows, max_chars=1200):
    """把 evidence windows 合成可送模型的小段。"""
    normalized = []
    for window in windows:
        text = window.get("text", "")
        if len(text) <= max_chars:
            normalized.append(window)
            continue

        lines = [line for line in text.splitlines() if line.strip()]
        part_lines = []
        part_ids = []
        part_no = 1
        for line in lines:
            if part_lines and len("\n".join(part_lines)) + len(line) > max_chars:
                new_window = dict(window)
                new_window["evidence_id"] = f"{window['evidence_id']}.{part_no}"
                new_window["window_segment_ids"] = part_ids
                new_window["source_segment_ids"] = [
                    sid for sid in window.get("source_segment_ids", []) if sid in set(part_ids)
                ]
                new_window["text"] = "\n".join(part_lines)
                normalized.append(new_window)
                part_lines = []
                part_ids = []
                part_no += 1
            part_lines.append(line)
            try:
                part_ids.append(int(line.split("\t", 1)[0].strip()))
            except Exception:
                pass

        if part_lines:
            new_window = dict(window)
            new_window["evidence_id"] = f"{window['evidence_id']}.{part_no}"
            new_window["window_segment_ids"] = part_ids
            new_window["source_segment_ids"] = [
                sid for sid in window.get("source_segment_ids", []) if sid in set(part_ids)
            ]
            new_window["text"] = "\n".join(part_lines)
            normalized.append(new_window)

    chunks = []
    current = []
    current_len = 0

    for window in normalized:
        text_len = len(window.get("text", ""))
        if current and current_len + text_len > max_chars:
            chunks.append(current)
            current = []
            current_len = 0
        current.append(window)
        current_len += text_len

    if current:
        chunks.append(current)

    result = []
    for idx, group in enumerate(chunks, 1):
        evidence_ids = [w["evidence_id"] for w in group]
        text = "\n\n".join(
            f"[{w['evidence_id']}]\n{w['text']}"
            for w in group
        )
        result.append({
            "chunk_id": f"C{idx}",
            "evidence_ids": evidence_ids,
            "windows": group,
            "text": text,
        })
    return result


def usage_from_response(response):
    usage = getattr(response, "usage", None) or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def add_usage(total, usage):
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value
    return total


def make_empty_answer(answer_key, yesno=False, reason="label 未命中相關句子"):
    value = "否" if yesno else "無法確認"
    return {
        answer_key: value,
        "reason": reason,
        "evidence": []
    }


# ==================== 核心函數 ====================

def label_segments_by_category(tid: str, context: str, model, chunked: bool = False):
    """Gemini/Gemma 標註四大類，與舊流程一致：完整 context 單次送出。"""
    if chunked:
        categories = ["核身", "申辦細節", "權利義務", "親簽"]
        lines = [l for l in context.split("\n") if l.strip()]
        chunk_size = 130
        overlap = 20
        merged = {cat: set() for cat in categories}

        chunks = []
        start = 0
        while start < len(lines):
            chunks.append(lines[start:start + chunk_size])
            if start + chunk_size >= len(lines):
                break
            start += (chunk_size - overlap)

        print(f"  [label] 共 {len(lines)} 句，分 {len(chunks)} 批處理（重疊 {overlap} 句）")
        for batch_idx, chunk_lines in enumerate(chunks, 1):
            chunk_context = "\n".join(chunk_lines)
            prompt = f"""
            你是電訪品質檢核助理。
            將逐字稿句子分到四類：核身、申辦細節、權利義務、親簽。
            規則：
            - 只回傳 sentence_id，不回傳 text。
            - 同一句可同時屬於多類。
            - 同一類若有多段，全部都要收集，不可遺漏。
            - 只要合理相關就納入，範圍寧寬勿窄。
            - 若某類真的完全無相關句子才填空陣列。

            只回傳 JSON，禁止任何其他文字：
            {{"核身":"1,3,5","申辦細節":"6,8,10","權利義務":"20,21","親簽":"25"}}
            （值為該類所有相關句子的 id，用逗號分隔）

            逐字稿（id TAB 文字）：
            {chunk_context}"""
            print(f"  [label] 批次 {batch_idx}/{len(chunks)}...")
            response = model.generate_content(prompt)
            raw_text = (getattr(response, "text", None) or "").strip()
            chunk_result = compact_label_sections(extract_json(raw_text), tid)
            for cat in categories:
                ids = chunk_result.get("sections", {}).get(cat, [])
                merged[cat].update(ids)

        final_result = {"id": tid}
        for cat in categories:
            sorted_ids = sorted(list(merged[cat]), key=lambda x: int(x) if str(x).isdigit() else 0)
            final_result[cat] = ",".join(sorted_ids)
        return final_result

    prompt = f"""
    你是電訪品質檢核助理。
    將逐字稿句子分到四類：核身、申辦細節、權利義務、親簽。
    規則：
    - 只回傳 sentence_id，不回傳 text。
    - 同一句可同時屬於多類。
    - 同一類若有多段，全部都要收集，不可遺漏。
    - 只要合理相關就納入，範圍寧寬勿窄。
    - 若某類真的完全無相關句子才填空陣列。

    只回傳 JSON，禁止任何其他文字：
    {{"核身":"1,3,5","申辦細節":"6,8,10","權利義務":"20,21","親簽":"25"}}
    （值為該類所有相關句子的 id，用逗號分隔）

    逐字稿（id TAB 文字）：
    {context}
    """.strip()

    response = model.generate_content(prompt)
    raw_text = (getattr(response, "text", None) or "").strip()
    label_data = compact_label_sections(extract_json(raw_text), tid)

    final_result = {"id": label_data.get("id") or tid}
    for cat, ids in label_data.get("sections", {}).items():
        seen = set()
        deduped = []
        for sid in ids:
            sid_str = str(sid).strip()
            if not sid_str or sid_str in seen:
                continue
            seen.add(sid_str)
            deduped.append(sid_str)
        final_result[cat] = ",".join(deduped)
    return final_result


def build_test_paper(tid, qset):
    """產生空白考卷"""
    return {
        "id": tid,
        "acquired_answer": [
            {
                "question_category": q["question_category"],
                "question": q["question"],
                "yesno": q.get("yesno", False),
                q["answer_key"]: "",
                "reason": "",
                "evidence": [{"sentid": ""}]
            }
            for q in qset
        ]
    }

def ask_one_question(transcript_json: str, answer_key: str, question_category: str,
                     question_text: str, label_json: str = "", yesno: bool = False, model=None,
                     trace_label: str = ""):
  # 共用規則
  common_rules = """
    <rule id="source_only">只能使用逐字稿中「明確出現」的資訊，「明確出現」= 逐字說出對應內容。不得推論、整體語氣、間接暗示。</rule>
    <rule id="evidence">evidence 填入支撐答案的句子或 reason 中提及的所有句子的，只有完全找不到任何相關句子才填空陣列。</rule>"""
  # 依題型決定答案規則
  if yesno:
      answer_rule = '<rule id="answer_format">VALUE 只能為「是」或「否」，不得回傳其他值。</rule>'
  else:
      answer_rule = '<rule id="answer_format">VALUE 為簡短文字，直接引用或摘錄逐字稿中的相關內容。只有完全找不到相關內容時，VALUE才填「無法確認」。</rule>'

  instruction = f"""
  <task>
    <role>電訪作業品質檢核專家</role>
    <question>{question_text}</question>
    <category>{question_category}</category>
    {answer_rule}{common_rules}
    <output>只回傳 JSON，不得有多餘文字：
    {{"VALUE": "答案", "reason": "依哪些句子得出結論", "evidence": [{{"sentid": 數字}}]}}
    </output>
  </task>
  """.strip()

  prompt = f"""
  任務說明：
  {instruction}

  逐字稿片段：
  {transcript_json}
  """

  response = model.generate_content(prompt)
  raw_text = (getattr(response, "text", None) or "").strip()
  obj = extract_json(raw_text)

  if "evidence" not in obj or not isinstance(obj.get("evidence"), list):
      obj["evidence"] = []
  value = obj.get("VALUE", None)
  obj.pop("VALUE", None)
  obj[answer_key] = value
  obj["_trace"] = {
      "trace_label": trace_label,
      "prompt": prompt,
      "response_raw": raw_text,
      "response_json": {k: v for k, v in obj.items() if k != "_trace"},
      "usage": usage_from_response(response),
      "finish_reason": getattr(response, "finish_reason", None),
      "error": getattr(response, "error", None),
  }
  return obj


def merge_candidate_answers(answer_key: str, question_category: str, question_text: str,
                            candidates, yesno: bool = False, model=None):
    """合併多個 evidence chunk 的候選答案。"""
    public_candidates = []
    for candidate in candidates:
        item = {k: v for k, v in candidate.items() if k != "_trace"}
        public_candidates.append(item)

    if yesno:
        answer_rule = 'VALUE 只能為「是」或「否」。若任一候選答案有明確證據支持「是」，且沒有相反證據，VALUE 填「是」；否則填「否」。'
    else:
        answer_rule = 'VALUE 為簡短文字。若所有候選答案都找不到資訊，VALUE 填「無法確認」。'

    prompt = f"""
你是電訪作業品質檢核專家，請合併同一題的多段候選答案。

問題分類：{question_category}
問題：{question_text}
答案規則：{answer_rule}

候選答案 JSON：
{json.dumps(public_candidates, ensure_ascii=False)}

只回傳 JSON，不得有多餘文字：
{{"VALUE": "最終答案", "reason": "合併原因", "evidence": [{{"sentid": 數字}}]}}
""".strip()

    response = model.generate_content(prompt)
    raw_text = (getattr(response, "text", None) or "").strip()
    obj = extract_json(raw_text)
    if "evidence" not in obj or not isinstance(obj.get("evidence"), list):
        obj["evidence"] = []
    value = obj.get("VALUE", None)
    obj.pop("VALUE", None)
    obj[answer_key] = value
    obj["_trace"] = {
        "prompt": prompt,
        "response_raw": raw_text,
        "response_json": {k: v for k, v in obj.items() if k != "_trace"},
        "usage": usage_from_response(response),
        "finish_reason": getattr(response, "finish_reason", None),
        "error": getattr(response, "error", None),
    }
    return obj

# def ask_one_question(transcript_json: str, answer_key: str, question_category: str,
#                      question_text: str, label_json: str = "", yesno: bool = False, model=None):
#   # 共用規則
#   common_rules = """
#     <rule id="source_only">判斷依據必須來自逐字稿。認定「有提到」的標準為「語意實質等同」：
#     1. 不要求逐字相同、不要求句型相同。
#     2. 若題目包含多個概念（如「提到Ａ，請評估Ｂ」），只要客服用語意表達出這幾個核心概念（例如「會有利息，請留意自身財務狀況」），即視為完全符合。
#     3. 嚴禁以「未明確逐字說出ＯＯＯ」為由判定為未提到。</rule>
#     <rule id="evidence">evidence 必須填入 reason 中提及的所有句子的 sentence_id（即使答案為「無法確認」或「否」）。若無句子才填空陣列。</rule>"""
#   # 依題型決定答案規則
#   if yesno:
#       answer_rule = '<rule id="answer_format">VALUE 只能為「是」或「否」。若客服的話語「實質涵蓋」了題目要求的所有核心精神，VALUE 必須填「是」；完全沒提到或缺少核心精神才填「否」。</rule>'
#   else:
#       answer_rule = '<rule id="answer_format">VALUE 為簡短文字，摘錄逐字稿中的相關內容。完全找不到相關內容才填「無法確認」。</rule>'

#   instruction = f"""
#   <task>
#     <role>電訪作業品質檢核專家</role>
#     <question>{question_text}</question>
#     <category>{question_category}</category>
#     {answer_rule}{common_rules}
#     <output>只回傳 JSON，不得有多餘文字：
#     {{"VALUE": "答案", "reason": "依哪些句子得出結論", "evidence": [{{"sentence_id": 數字}}]}}
#     </output>
#   </task>
#   """.strip()

#   prompt = f"""
#   任務說明：
#   {instruction}

#   原逐字稿 JSON：
#   {transcript_json}

#   逐句標註 JSON：
#   {label_json}
#   """

#   response = model.generate_content(prompt)
#   raw_text = (getattr(response, "text", None) or "").strip()
#   obj = extract_json(raw_text)

#   if "evidence" not in obj or not isinstance(obj.get("evidence"), list):
#       obj["evidence"] = []
#   value = obj.get("VALUE", None)
#   obj.pop("VALUE", None)
#   obj[answer_key] = value
#   return obj

# def ask_one_question(transcript_json: str, answer_key: str, question_category: str,
#                      question_text: str, label_json: str = "", yesno: bool = False, model=None):
#     """單題呼叫"""
#     extra = ""
#     if yesno:
#         extra = '－此題 "VALUE" 只能為 "是"、"否"、"無法確認"\n'

#     instruction = f"""
#     角色：你是一位嚴謹的電訪作業品質檢核專家。

#     任務：根據下方逐字稿，回答單一問題：{question_text}

#     問題分類：{question_category}

#     原則：
#     －僅使用逐字稿可支持的內容；若資訊不足，請回傳 VALUE = 無法確認。
#     －evidence是字典型態，僅填出現關鍵資訊的 sentence_id（數字），可包含多筆。
#     －只回傳 JSON，不得包含多餘文字、說明、反引號或程式碼區塊。
#     {extra}
#     輸出 JSON 物件（無其他文字）：
#     {{
#     "VALUE": 值,
#     "reason": "簡要說明依哪些句子得出結論",
#     "evidence": [{{"sentence_id": 數字}}, ...]
#     }}
#     """.strip()

#     prompt = f"""
#     任務說明：
#     {instruction}

#     原逐字稿 JSON：
#     {transcript_json}

#     逐句標註 JSON：
#     {label_json}
#     """

#     response = model.generate_content(prompt)
#     raw_text = (getattr(response, "text", None) or "").strip()
#     obj = extract_json(raw_text)

#     if "evidence" not in obj or not isinstance(obj.get("evidence"), list):
#         obj["evidence"] = []
#     value = obj.get("VALUE", None)
#     obj.pop("VALUE", None)
#     obj[answer_key] = value
#     return obj


# ==================== 主程式函數 ====================

def run_qa_on_transcript_json(
    INPUT_JSON,
    model,
    question_set_path="questionset_0206.xlsx",
    audio_item_path="audioitem_0206.xlsx",
    output_dir=None
):
    """
    主程式：處理單一逐字稿 JSON 檔案

    參數:
        INPUT_JSON: 逐字稿 JSON 檔案路徑
        model: LLM 模型實例（支援 Gemini、Gemma 等）
        question_set_path: 題組 Excel 檔案路徑
        audio_item_path: audio_id 對應表 Excel 檔案路徑
        output_dir: 輸出目錄路徑（若為 None 則輸出到原檔案所在目錄）
    """
    print(f"\n{'='*60}")
    print(f"處理逐字稿：{INPUT_JSON}")
    print(f"{'='*60}")

    # 從路徑字串取出檔名和 stem（GCS / 本機通用）
    _norm = INPUT_JSON.replace("\\", "/")
    _fname = _norm.split("/")[-1]
    stem = _fname.rsplit(".", 1)[0] if "." in _fname else _fname

    # 讀取逐字稿 JSON（雲地通用）
    data = gcs_read_json(INPUT_JSON)

    tid = data.get("id") or stem
    segments = data.get("segments", [])

    print(f"逐字稿 ID：{tid}")
    print(f"句子數量：{len(segments)}")

    # 決定輸出目錄（字串，雲地通用）
    if output_dir:
        out_dir_str = output_dir.replace("\\", "/").rstrip("/")
        if not USE_GCS:
            pathlib.Path(out_dir_str).mkdir(parents=True, exist_ok=True)
        print(f"輸出目錄：{out_dir_str}")
    else:
        out_dir_str = "/".join(_norm.split("/")[:-1])

    # 建立 sentence_id 索引
    seg_index = {}
    for seg in segments:
        try:
            sid = int(seg.get("sentence_id"))
        except Exception:
            try:
                sid = int(str(seg.get("sentence_id")).strip())
            except Exception:
                continue
        seg_index[sid] = {
            "raw_timestamp": seg.get("raw_timestamp"),
            "text": seg.get("text")
        }

    # 建立模型用的上下文
    context = build_context(segments)
    context_chars = len(context)
    context_tokens = context_chars / 1.2  # 實測：繁中逐字稿約 1.2 chars/token
    duration_seconds = transcript_end_seconds(segments)
    use_chunked_qa = context_tokens > CHUNKED_QA_CONTEXT_TOKENS
    qa_mode = "chunked_evidence" if use_chunked_qa else "full_context"
    print(f"逐字稿長度 {duration_seconds / 60:.1f} 分鐘，context {context_chars} 字元（≈ {context_tokens:.0f} tokens），QA 模式：{qa_mode}")

    # === 步驟 1：產生標註 ===
    print("\n[步驟 1] 呼叫 label_segments_by_category 產生四大類標註...")
    label_data = label_segments_by_category(tid, context, model, chunked=use_chunked_qa)

    # === 步驟 2：儲存標註結果 ===
    label_path = path_join(out_dir_str, stem + "_label.json")
    gcs_write_json(label_path, label_data)
    print(f"[步驟 2] 標註結果已儲存：{label_path}")

    # === 步驟 3：動態載入題組 ===
    print(f"\n[步驟 3] 動態載入題組...")
    print(f"  - 題組檔案：{question_set_path}")
    print(f"  - 對應表檔案：{audio_item_path}")
    print(f"  - audio_id：{tid}")

    qset = build_dynamic_qset(question_set_path, audio_item_path, tid)

    # === 步驟 4：建立空白考卷 ===
    print(f"\n[步驟 4] 建立空白考卷（共 {len(qset)} 題）...")
    test_paper = build_test_paper(tid, qset)
    test_path = path_join(out_dir_str, stem + "_test.json")
    gcs_write_json(test_path, test_paper)
    print(f"空白考卷已儲存：{stem}_test.json")

    # === 步驟 5：逐題作答 ===
    print(f"\n[步驟 5] 開始逐題作答...")
    label_json = json.dumps(label_data, ensure_ascii=False)
    qa_trace = {
        "id": tid,
        "source": INPUT_JSON,
        "label_path": label_path,
        "settings": {
            "qa_mode": qa_mode,
            "duration_seconds": duration_seconds,
            "context_chars": context_chars,
            "context_tokens_est": round(context_tokens),
            # "chunked_threshold_seconds": CHUNKED_QA_THRESHOLD_SECONDS,
            "context_threshold_tokens": CHUNKED_QA_CONTEXT_TOKENS,
            "evidence_window": 3,
            "evidence_chunk_max_chars": 1200,
        },
        "llm_usage_total": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "questions": []
    }

    # print("context")
    # print(context)
    for idx, q in enumerate(qset, 1):
        print(f"  [{idx}/{len(qset)}] {q['question_category']}: {q['question']}")

        matched_ids = []
        filtered_ids = []
        filter_keywords = []
        evidence_windows = []
        evidence_chunks = []
        if use_chunked_qa:
            matched_ids = parse_label_ids(label_data, q["question_category"])
            # filtered_ids, filter_keywords = filter_ids_by_question_keywords(
            #     segments,
            #     matched_ids,
            #     q["question_category"],
            #     q["question"],
            #     scan_window=1,
            # )
            filtered_ids, filter_keywords = matched_ids, []
            evidence_windows = build_evidence_windows(segments, filtered_ids, window=3)
            evidence_chunks = chunk_evidence_windows(evidence_windows, max_chars=1200)
            print(
                f"    label 命中 {len(matched_ids)} 句，"
                f"題目篩選 {len(filtered_ids)} 句，"
                f"evidence {len(evidence_windows)} 段，chunk {len(evidence_chunks)} 段"
            )
        else:
            print("    full context 模式：不使用 label/evidence chunk 篩句")

        question_trace = {
            "index": idx,
            "qa_mode": qa_mode,
            "question_category": q["question_category"],
            "question": q["question"],
            "answer_key": q["answer_key"],
            "yesno": q.get("yesno", False),
            "label_source": {
                "matched_segment_ids": matched_ids,
                "question_filter_keywords": filter_keywords,
                "filtered_segment_ids": filtered_ids,
            },
            "evidence_windows": evidence_windows,
            "evidence_chunks": [],
            "chunk_answers": [],
            "merge": None,
            "final_answer": None,
            "llm_usage_total": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        }

        if not use_chunked_qa:
            ans = ask_one_question(
                transcript_json=context,
                answer_key=q["answer_key"],
                question_category=q["question_category"],
                question_text=q["question"],
                label_json=label_json,
                yesno=q.get("yesno", False),
                model=model,
                trace_label="full_context",
            )
            trace = ans.get("_trace", {})
            usage = trace.get("usage", {})
            add_usage(question_trace["llm_usage_total"], usage)
            add_usage(qa_trace["llm_usage_total"], usage)
            question_trace["chunk_answers"].append(trace)
        elif not evidence_chunks:
            ans = make_empty_answer(
                q["answer_key"],
                yesno=q.get("yesno", False),
                reason="label 未命中相關句子，未呼叫 Gemma"
            )
        else:
            candidates = []
            for chunk in evidence_chunks:
                question_trace["evidence_chunks"].append({
                    "chunk_id": chunk["chunk_id"],
                    "evidence_ids": chunk["evidence_ids"],
                    "window_segment_ids": [
                        sid
                        for window in chunk["windows"]
                        for sid in window.get("window_segment_ids", [])
                    ],
                    "text": chunk["text"],
                })
                chunk_answer = ask_one_question(
                    transcript_json=chunk["text"],
                    answer_key=q["answer_key"],
                    question_category=q["question_category"],
                    question_text=q["question"],
                    label_json=label_json,
                    yesno=q.get("yesno", False),
                    model=model,
                    trace_label=chunk["chunk_id"],
                )
                trace = chunk_answer.get("_trace", {})
                usage = trace.get("usage", {})
                add_usage(question_trace["llm_usage_total"], usage)
                add_usage(qa_trace["llm_usage_total"], usage)
                question_trace["chunk_answers"].append(trace)
                candidates.append(chunk_answer)

            if len(candidates) == 1:
                ans = candidates[0]
            else:
                ans = merge_candidate_answers(
                    answer_key=q["answer_key"],
                    question_category=q["question_category"],
                    question_text=q["question"],
                    candidates=candidates,
                    yesno=q.get("yesno", False),
                    model=model,
                )
                merge_trace = ans.get("_trace", {})
                usage = merge_trace.get("usage", {})
                add_usage(question_trace["llm_usage_total"], usage)
                add_usage(qa_trace["llm_usage_total"], usage)
                question_trace["merge"] = merge_trace

        ans_public = {k: v for k, v in ans.items() if k != "_trace"}
        question_trace["final_answer"] = ans_public
        qa_trace["questions"].append(question_trace)

        # 回填答案
        test_paper["acquired_answer"][idx-1][q["answer_key"]] = ans.get(q["answer_key"])
        test_paper["acquired_answer"][idx-1]["reason"] = ans.get("reason")
        test_paper["acquired_answer"][idx-1]["evidence"] = ans.get("evidence", [])
        test_paper["acquired_answer"][idx-1]["llm_usage"] = question_trace["llm_usage_total"]

    # === 步驟 6：補充 evidence 資訊 ===
    print(f"\n[步驟 6] 補充 evidence 的時間戳記和文字...")
    result_obj = {
        "id": tid,
        "llm_usage_total": qa_trace["llm_usage_total"],
        "acquired_answer": test_paper["acquired_answer"]
    }
    result_obj = enrich_evidence(result_obj, seg_index)

    # === 步驟 7：輸出最終結果 ===
    print(f"\n[步驟 7] 寫入最終結果 JSON...")
    out_path = path_join(out_dir_str, stem + "_test_done.json")
    gcs_write_json(out_path, result_obj)
    trace_path = path_join(out_dir_str, stem + "_trace.json")
    gcs_write_json(trace_path, qa_trace)
    print(f"[步驟 7] 完成：{out_path}")
    print(f"[步驟 7] Trace 已儲存：{trace_path}")
    print(
        "[USAGE][Gemma][QA_TOTAL] "
        f"prompt_tokens={qa_trace['llm_usage_total'].get('prompt_tokens', 0)} "
        f"completion_tokens={qa_trace['llm_usage_total'].get('completion_tokens', 0)} "
        f"total_tokens={qa_trace['llm_usage_total'].get('total_tokens', 0)}"
    )

    print(f"\n{'='*60}")
    print(f"✓ 處理完成！")
    print(f"  - 標註檔案：{label_path}")
    print(f"  - 考卷檔案：{test_path}")
    print(f"  - 答案檔案：{out_path}")
    print(f"  - Trace 檔案：{trace_path}")
    print(f"{'='*60}\n")

    return result_obj


def run_qa_from_folder(
    ROOT_DIR,
    model,
    question_set_path,
    audio_item_path,
    pattern="*_transcript_*.json",
    recursive=True,
    output_dir=None
):
    """
    批次處理：遞迴處理整個資料夾的逐字稿 JSON

    參數:
        ROOT_DIR: 根目錄
        model: LLM 模型實例（支援 Gemini、Gemma 等）
        pattern: 檔案名稱模式
        recursive: 是否遞迴搜尋子目錄
        question_set_path: 題組 Excel 檔案路徑
        audio_item_path: audio_id 對應表 Excel 檔案路徑
        output_dir: 輸出目錄路徑（若為 None 則輸出到transcript.json所在目錄）
    """
    root = pathlib.Path(ROOT_DIR)
    files = list(root.rglob(pattern)) if recursive else list(root.glob(pattern))
    print(f"找到 {len(files)} 個檔案（pattern={pattern}，recursive={recursive}）")

    results = []
    for i, p in enumerate(sorted(files), 1):
        try:
            print(f"\n[{i}/{len(files)}] 處理：{p.name}")
            res = run_qa_on_transcript_json(
                str(p),
                model=model,
                question_set_path=question_set_path,
                audio_item_path=audio_item_path,
                output_dir=output_dir
            )
            results.append(res)
        except Exception as e:
            print(f"[{i}/{len(files)}] 發生錯誤：{p} -> {e}")

    print(f"\n完成。成功 {len(results)} 件，失敗 {len(files) - len(results)} 件。")
    return results

# ── 套用格式化邏輯 ──
def fmt_evidence(evs):
    """將 evidence list 轉成可讀的多行文字"""
    if not evs or not isinstance(evs, list):
        return ''
    return '\n'.join(
        f"[{ev.get('sentence_id', '')}] {ev.get('raw_timestamp', '')}  {ev.get('text', '')}"
        for ev in evs if isinstance(ev, dict)
    )

def get_checkpoints(row):
    """檢核點：特殊題直接標記；是非題異常答案是「否」；其他題是「無法確認」"""
    q = str(row['質檢問題'])
    if '是否為投資型商品' in q:
        return '不用分正常異常'
    return '否' if row['是非題'] else '無法確認'

def get_qa_result(row, invest_gate_map):
    """AI質檢結果：考慮投資型商品閘門邏輯"""
    q      = str(row['質檢問題'])
    answer = str(row['AI回答']).strip()

    if '是否為投資型商品' in q:
        return '不用分正常異常'

    if '如為投資型解約' in q:
        if invest_gate_map.get(row['音檔名稱'], '') == '否': #非投資型商品
            # 非投資型商品：這些題目不適用，一律正常
            return '正常'

    if row['是非題']:
        return '異常' if answer == '否' else '正常'
    else:
        return '異常' if answer == '無法確認' else '正常'
