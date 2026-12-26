import pandas as pd
import numpy as np
import os
import re
import unicodedata
from datetime import datetime

def exceltodict(keyword_path):
    sheets_dict = {}
    # BytesIO 傳入時 pandas 無法自動偵測格式，需指定 engine
    xls = pd.ExcelFile(keyword_path, engine="openpyxl")

    for sheet_name in xls.sheet_names:
        try:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            df.columns = [col.strip() for col in df.columns]  # 修正欄位名稱，防止空格

            # 檢查是否有必要的欄位
            if 'TOPIC' not in df.columns or 'KEYWORD' not in df.columns:
                print(f"[SKIP] Sheet '{sheet_name}': Missing TOPIC or KEYWORD columns")
                continue

            # 檢查是否有資料
            if df.empty:
                print(f"[SKIP] Sheet '{sheet_name}': No data")
                continue

            keywords_dict = {}

            for _, row in df.iterrows():
                topic = str(row["TOPIC"]).strip()
                keyword = str(row["KEYWORD"]).strip()

                # 跳過空值
                if topic == 'nan' or keyword == 'nan' or not topic or not keyword:
                    continue

                if topic not in keywords_dict:
                    keywords_dict[topic] = []
                keywords_dict[topic].append(keyword)

            # 只有當有有效關鍵字時才加入
            if keywords_dict:
                sheets_dict[sheet_name] = keywords_dict
                print(f"[OK] Loaded sheet '{sheet_name}': {len(keywords_dict)} topics")

        except Exception as e:
            print(f"[ERROR] Skipping sheet '{sheet_name}': {e}")
            continue

    return sheets_dict


def _get_allowed_topics(filename: str, role: str, unit: str, channel_map: dict) -> set:
    """
    依角色篩選器 + 聲道對應，決定這份逐字稿應比對的關鍵字 TOPIC 集合。

    role: "客服" | "客戶" | "不分"
    unit: "1"=服中, "2"=智客, "3"=直效（無聲道）
    channel_map: e.g. {"1": {"客服": "_left", "客戶": "_right"}, "2": {...}}

    回傳 set，例如：{"客服", "不分"} 或 {"客戶", "不分"} 或 {"客服", "客戶", "不分"}
    """
    fname_lower = filename.lower()

    if role == "不分":
        # 不分模式：使用完整逐字稿（不含 _left/_right），比對所有 TOPIC
        return {"客服", "客戶", "不分"}

    if unit not in channel_map:
        # 直效或無聲道設定 → 完整逐字稿，依角色比對對應 TOPIC + 不分
        return {role, "不分"}

    ch_map = channel_map[unit]  # e.g. {"客服": "_left", "客戶": "_right"}

    # 檢查檔名是否符合指定角色的聲道 suffix
    role_suffix = ch_map.get(role, "")
    if role_suffix and role_suffix in fname_lower:
        return {role, "不分"}

    # 檔名不含任何聲道 suffix（完整逐字稿）→ 不參與此角色模式的比對
    return set()


def _is_complete_transcript(filename: str, channel_map: dict, unit: str) -> bool:
    """
    判斷此檔是否為「完整逐字稿」（不含任何聲道 suffix）。
    """
    fname_lower = filename.lower()
    if unit not in channel_map:
        return True  # 直效沒有聲道，全部視為完整逐字稿
    ch_map = channel_map[unit]
    all_suffixes = list(ch_map.values())  # e.g. ["_left", "_right"]
    return not any(s in fname_lower for s in all_suffixes)


def run_callcompliance(
    transcript_paths,
    keyword_path,
    role: str = "不分",
    unit: str = "3",
    channel_map: dict = None,
    debug: bool = False,
    keywords_dict=None,
):
    """
    逐字稿關鍵字比對主函式。

    role: "客服" | "客戶" | "不分"
        - 客服：只比對對應聲道（_left/服中 或 _right/智客）+ 客服&不分關鍵字
        - 客戶：只比對對應聲道（_right/服中 或 _left/智客）+ 客戶&不分關鍵字
        - 不分：只比對完整逐字稿（無 _left/_right suffix）+ 所有關鍵字
    unit: "1"=服中, "2"=智客, "3"=直效（無聲道）
    channel_map: 聲道對應表，e.g. {"1": {"客服": "_left", "客戶": "_right"}, ...}
    """
    from app.utils.gcs import USE_GCS, exists as gcs_exists, read_text as gcs_read_text, read_bytes as gcs_read_bytes
    from io import BytesIO

    if channel_map is None:
        channel_map = {}

    # 讀取關鍵字：優先使用已解析的 dict（避免重新讀檔）
    if keywords_dict is not None:
        sheets_dict = keywords_dict
    elif USE_GCS:
        sheets_dict = exceltodict(BytesIO(gcs_read_bytes(keyword_path)))
    else:
        sheets_dict = exceltodict(keyword_path)

    results_list = []  # 儲存所有匹配結果

    for file_path in transcript_paths:
        print(f"file_path:{file_path}")
        if not file_path.endswith(".txt"):
            continue  # 只處理 txt 檔

        # 檢查檔案是否存在
        if USE_GCS:
            if not gcs_exists(file_path):
                continue
        else:
            if not os.path.isfile(file_path):
                continue

        filename = file_path.replace("\\", "/").split("/")[-1]

        # ── 依角色 + 聲道決定這份逐字稿要比對哪些 TOPIC ──
        if role == "不分":
            # 不分模式：只處理完整逐字稿（不含 _left/_right）
            if not _is_complete_transcript(filename, channel_map, unit):
                print(f"[SKIP] 不分模式跳過聲道檔：{filename}")
                continue
            allowed_topics = {"客服", "客戶", "不分"}
        else:
            # 客服/客戶模式：只處理對應聲道的逐字稿
            allowed_topics = _get_allowed_topics(filename, role, unit, channel_map)
            if not allowed_topics:
                print(f"[SKIP] {role}模式跳過非對應聲道檔：{filename}")
                continue

        print(f"[比對] {filename} | role={role} | allowed_topics={allowed_topics}")

        # 初始化關鍵字匹配標記（只針對 allowed_topics 內的關鍵字）
        keyword_found = {}
        for sheet_name, topic_kw_dict in sheets_dict.items():
            for topic, keywords in topic_kw_dict.items():
                if topic not in allowed_topics:
                    continue
                for keyword in keywords:
                    keyword_found[(sheet_name, topic, keyword)] = False

        # 讀取 txt 文件
        if USE_GCS:
            lines = gcs_read_text(file_path).splitlines(keepends=True)
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()

        for line_num, line in enumerate(lines, start=1):
            modified_line = line.strip()

            for sheet_name, topic_kw_dict in sheets_dict.items():
                for topic, keywords in topic_kw_dict.items():
                    if topic not in allowed_topics:
                        continue
                    for keyword in keywords:
                        if keyword in modified_line:
                            results_list.append({
                                "來源": sheet_name,
                                "角色": topic,
                                "關鍵字": keyword,
                                "逐字稿名稱": filename,
                                "比對行數": line_num,
                                "逐字稿時間": modified_line,
                                "檔案": file_path,
                            })
                            keyword_found[(sheet_name, topic, keyword)] = True

        # 未比對到的關鍵字補「否」的 row
        for (sheet_name, topic, keyword), found in keyword_found.items():
            if not found:
                results_list.append({
                    "來源": sheet_name,
                    "角色": topic,
                    "關鍵字": keyword,
                    "逐字稿名稱": filename,
                    "比對行數": "空值",
                    "逐字稿時間": "空值",
                    "檔案": file_path,
                })

    # 轉換結果為 DataFrame
    if not results_list:
        print("[WARNING] No matching results found. Creating empty DataFrame.")
        df_results = pd.DataFrame(columns=["來源", "角色", "關鍵字", "逐字稿名稱", "比對行數", "逐字稿時間", "檔案", "是否比對到"])
    else:
        df_results = pd.DataFrame(results_list)
        df_results["是否比對到"] = np.where(
            (df_results["比對行數"] == "空值") & (df_results["逐字稿時間"] == "空值"),
            "否", "是"
        )

    return df_results
