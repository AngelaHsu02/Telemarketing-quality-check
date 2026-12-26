<div align="center">

# Telemarketing-quality-check（AIQA）

**電銷／電訪錄音 AI 質檢平台：用 Whisper 把錄音轉成逐字稿，再用關鍵字規則和 LLM 逐題檢核，最後由審核人員確認。**

An end-to-end AI speech quality assurance platform that automates compliance auditing using Whisper STT and LLM-based rule validation. Built with FastAPI, Streamlit, and Docker to support enterprise deployment in regulated financial environments.

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/STT%20API-FastAPI-009688?logo=fastapi&logoColor=white)
![Whisper](https://img.shields.io/badge/STT-Whisper%20large--v3-412991?logo=openai&logoColor=white)
![vLLM](https://img.shields.io/badge/LLM-Gemma--3--27B%20on%20vLLM-4285F4?logo=google&logoColor=white)
![Docker](https://img.shields.io/badge/deploy-Docker%20Compose-2496ED?logo=docker&logoColor=white)

[功能](#功能) · [架構](#架構) · [快速開始](#快速開始) · [設定](#設定) · [使用方式](#使用方式) · [專案結構](#專案結構)

</div>

---

## 目錄

- [為什麼需要它](#為什麼需要它)
- [功能](#功能)
- [架構](#架構)
- [快速開始](#快速開始)
  - [前置需求](#前置需求)
  - [Docker Compose（建議）](#docker-compose建議)
  - [本機執行 aiqa-web](#本機執行-aiqa-web)
- [設定](#設定)
- [使用方式](#使用方式)
- [輸入範本](#輸入範本)
- [Whisper Service API](#whisper-service-api)
- [專案結構](#專案結構)
- [隱私與安全](#隱私與安全)
- [已知限制](#已知限制)
- [授權](#授權)

## 為什麼需要它

金融業的電話錄音（保單借款、解約、契約變更等電訪）都要依法規抽檢，例如：

- 有沒有核對客戶身分
- 有沒有說明權利義務與風險
- 有沒有確認是本人親簽

人工聽錄音一通就要好幾分鐘，標準也容易因人而異。AIQA 把流程自動化，審核人員只要看 AI 標出的證據段落再做確認：

1. 錄音前處理：分聲道、降噪、VAD
2. 轉成逐字稿
3. 關鍵字規則比對
4. LLM 依題組逐題作答，並附上逐字稿中的證據段落

**完全可以在地端執行**：STT（Whisper）和 LLM（Gemma-3-27B on vLLM）都可以跑在自己的 GPU 上，錄音和逐字稿不必離開內網。

## 功能

- **音檔前處理與轉錄**（whisper-service）
  - 左右聲道分離（客服／客戶），使用 noisereduce 降噪、Silero VAD 切掉靜音
  - Whisper large-v3 轉錄，再用 OpenCC 把簡體轉成繁體，輸出帶時間戳的 `txt` 和 `json`
  - **GPU 排隊**：FIFO job queue；VRAM 不足時會等待，因為它和 vLLM 共用同一張 GPU
  - 也可以改用 Azure OpenAI Whisper API
- **關鍵字比對**：用「必有」和「禁止」兩份詞庫，依角色（客服／客戶／不分）比對對應聲道，列出命中的行數和時間點
- **AI 質檢**
  - 先把逐字稿標註成四大類：`核身`、`申辦細節`、`權利義務`、`親簽`
  - **動態題組**：固定題加上依交易項目（`audio_id → item`）帶出的彈性題
  - 每一題只把相關的證據窗口送給 LLM，回答附上證據；是非題會自動辨識
  - 長通話會分段處理（chunked QA），配合 Gemma 3072 token 的上下文上限
  - 支援 **Gemma（地端 vLLM，預設）**、Gemini、Azure OpenAI GPT、Ollama
- **專案管理**
  - 每個受理編號一個專案，記錄操作紀錄；可以查看歷史結果
  - 可以複製（Clone）既有專案的設定，也可以填寫質檢回饋
  - 帳密登入，支援多人同時使用
- **兩種儲存模式**
  - `USE_GCS=false`：存在本機 `data/`
  - `USE_GCS=true`：存在 Google Cloud Storage
  - 內建 8503 檔案伺服器，回傳 UTF-8 中文檔案時不會亂碼，也可以代理 GCS 的目錄列表

## 架構

```mermaid
flowchart LR
    U([審核人員]) -->|瀏覽器 :8501| WEB

    subgraph WEBC["aiqa-web（Streamlit）"]
        WEB[Web UI<br/>專案 / 上傳 / 結果]
        KW[關鍵字比對<br/>callcompliance]
        QA[AI 質檢<br/>qa_agent]
        FS[File Server :8503]
    end

    subgraph STT["whisper-service（FastAPI :9001）"]
        Q[FIFO Job Queue<br/>VRAM 等待]
        PRE[分聲道 · 降噪 · VAD]
        WH[Whisper large-v3<br/>+ OpenCC 簡轉繁]
    end

    subgraph LLM["on-premise-llm（vLLM :8000）"]
        G[Gemma-3-27B QAT<br/>OpenAI 相容 API]
    end

    WEB -->|POST /transcribe/job| Q --> PRE --> WH
    WH -->|逐字稿 txt/json| DATA[(data/ 或 GCS)]
    DATA --> KW
    DATA --> QA
    QA -->|/v1/chat/completions| G
    QA -.->|選用| EXT[Gemini / Azure GPT / Ollama]
    KW & QA -->|結果 xlsx| DATA
    FS --- DATA
```

| 服務 | 目錄 | Port | 硬體 | 說明 |
|---|---|---|---|---|
| **aiqa-web** | [`aiqa-web/`](aiqa-web) | 8501（UI）、8503（檔案） | CPU | `app/main.py` 會同時啟動 Streamlit 和檔案伺服器 |
| **whisper-service** | [`whisper-service/`](whisper-service) | 9001 | NVIDIA GPU（約 9 GB VRAM） | 非同步轉錄 job API |
| **on-premise-llm** | [`on-premise-llm/`](on-premise-llm) | 8000 | NVIDIA GPU（建議 24 GB 以上） | vLLM 服務，詳見 [on-premise-llm/README.md](on-premise-llm/README.md) |

三個服務透過外部 Docker 網路 `aiqa_net` 互相連線，用服務名稱當主機名稱，例如 `http://whisper-service:9001`。

## 快速開始

### 前置需求

- Docker、Docker Compose，以及 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)（兩個 GPU 服務需要）
- 一張 VRAM 足夠同時放 Gemma（約 62%）和 Whisper（約 9 GB）的 GPU；也可以分開放在兩台機器上
- 大型檔案**沒有放進 repo**，請依下表準備：

| 檔案 | 放置位置 | 必要性 |
|---|---|---|
| Gemma-3-27B QAT 權重 | `on-premise-llm/models/gemma-3-27b-it-qat-compressed-tensors/` | 必要，見 [on-premise-llm/README.md](on-premise-llm/README.md) |
| Whisper `large-v3.pt` | `aiqa-web/vendor/large-v3.pt` | 選用；沒有的話第一次執行會自動下載 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | `aiqa-web/vendor/silero-vad/` | 選用；沒有的話會用 `torch.hub` 從線上載入 |
| [FFmpeg](https://github.com/BtbN/FFmpeg-Builds/releases) Windows build | `aiqa-web/vendor/ffmpeg-master-latest-win64-gpl/` | 只有在 Windows 本機執行才需要；容器裡已經用 apt 安裝 |

> whisper-service 會把 `../aiqa-web/data` 和 `../aiqa-web/vendor` 掛進容器，和前端共用音檔與模型。

### Docker Compose（建議）

```bash
git clone https://github.com/AngelaHsu02/Telemarketing-quality-check.git
cd Telemarketing-quality-check

docker network create aiqa_net

# 1) LLM（第一次需要 build，模型很大，要等一段時間）
(cd on-premise-llm && docker compose up -d --build)

# 2) STT
(cd whisper-service && docker compose up -d --build)

# 3) Web
cp aiqa-web/.env.example aiqa-web/.env      # 至少填 VALID_USERNAME / VALID_PASSWORD
(cd aiqa-web && docker compose up -d --build)
```

開啟 <http://localhost:8501>，用 `.env` 裡設定的帳密登入。

### 本機執行 aiqa-web

適合開發時使用。Whisper 和 LLM 仍然在容器或遠端主機上跑。

```bash
cd aiqa-web
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # 把 WHISPER_SERVICE_URL / GEMMA_API_URL 指向實際位置
python app/main.py      # 啟動 Streamlit :8501 和 File Server :8503
```

## 設定

`aiqa-web/.env`，完整範本見 [`aiqa-web/.env.example`](aiqa-web/.env.example)：

| 變數 | 說明 | 預設 |
|---|---|---|
| `VALID_USERNAME` / `VALID_PASSWORD` | Web 登入帳密 | — |
| `WHISPER_SERVICE_URL` | whisper-service 位址 | `http://whisper-service:9001` |
| `GEMMA_API_URL` | vLLM chat completions 端點 | `http://on-premise-llm:8000/v1/chat/completions` |
| `OLLAMA_API_URL` | Ollama 端點（選用） | `http://localhost:11434/api/generate` |
| `GOOGLE_API_KEY` | Gemini（選用） | — |
| `AZURE_API_KEY` / `AZURE_ENDPOINT` / `AZURE_API_VERSION` / `AZURE_DEPLOYMENT` | Azure OpenAI GPT（選用） | — |
| `WHISPER_API_KEY` / `WHISPER_ENDPOINT` / `WHISPER_API_VERSION` / `WHISPER_DEPLOYMENT` | Azure Whisper API（選用） | — |
| `USE_GCS` / `GCS_BUCKET` / `GOOGLE_APPLICATION_CREDENTIALS` | GCS 儲存模式 | `false` / `aiqa-data` / — |
| `FILE_SERVER_HOST` | 瀏覽器連得到的檔案伺服器主機；通常會自動偵測 | 空 |

whisper-service 的參數寫在它的 `docker-compose.yml` 裡：

| 變數 | 說明 | 預設 |
|---|---|---|
| `WHISPER_GPU_INDEX` | 使用哪一張 GPU | `0` |
| `WHISPER_MIN_FREE_VRAM_GB` | 至少要有多少可用 VRAM 才開始轉錄 | `9` |
| `WHISPER_VRAM_WAIT_TIMEOUT_SEC` / `WHISPER_VRAM_POLL_SEC` | 等待 VRAM 的上限秒數與輪詢間隔 | `600` / `10` |

Whisper 模型大小在 [`aiqa-web/app/utils/config.py`](aiqa-web/app/utils/config.py) 的 `WHISPER_MODEL_SIZE` 統一設定（預設 `large-v3`）。

## 使用方式

1. **開新專案**：輸入受理編號，選擇受理單位（服中／智客／直效，決定聲道對應方式）。
2. **上傳**：可以上傳錄音（送 whisper-service 轉錄，頁面會顯示前面還有幾個 job 在排隊），也可以直接上傳現成的逐字稿。
3. **比對關鍵字**頁籤：
   1. 上傳關鍵字 xlsx
   2. 選擇要比對的角色
   3. 檢視每個關鍵字的命中情形和時間點
   4. 下載結果
4. **AI 質檢**頁籤：
   1. 上傳題組 xlsx 和音檔項目 xlsx
   2. 選擇模型
   3. 執行後檢視每一題的回答、理由和逐字稿證據
   4. 填寫回饋
5. **歷史結果查看**：依員工編號、受理單位、受理編號查詢過去的專案，可以 Clone 設定重新執行。

所有檔案都存在 `data/<受理編號>/`（或 GCS 上相同的路徑），包含音檔、逐字稿、比對結果和 `操作紀錄.log`。

## 輸入範本

範本放在 [`aiqa-web/templates/`](aiqa-web/templates)，UI 上也可以直接下載。

| 檔案 | 工作表與欄位 | 用途 |
|---|---|---|
| `keywords_sample.xlsx` | `必有`、`禁止` 兩張表，欄位是 `TOPIC`（客服／客戶／不分）和 `KEYWORD` | 關鍵字規則 |
| `questionset_sample.xlsx` | `fixed`：`question_category`、`question_text`<br/>`flexible`：`item`、`question_category`、`question_text` | 固定題和依交易項目帶出的彈性題 |
| `audioitem_sample.xlsx` | `audio_id`、`item` | 指定每個音檔的交易項目（內容是虛構的範例資料） |

## Whisper Service API

| Method | Path | 說明 |
|---|---|---|
| `POST` | `/transcribe/job` | 送出轉錄工作，body 欄位：`input_folder`、`output_dir`、`model_size`、`include_basenames`、`user_split` |
| `GET` | `/jobs/{job_id}/status` | 查詢進度與結果 |
| `GET` | `/queue` | 查詢排隊狀況和 GPU 是否忙碌 |

FastAPI 會自動產生互動文件：<http://localhost:9001/docs>。

## 專案結構

```text
.
├── aiqa-web/                    # 前端與質檢邏輯（Streamlit）
│   ├── app/
│   │   ├── main.py              # 入口：啟動 Streamlit 和 File Server
│   │   ├── serve.py             # :8503 檔案伺服器（UTF-8、可代理 GCS）
│   │   ├── ui/web.py            # Streamlit UI
│   │   ├── audio/               # whisper-service client、Azure Whisper、音檔時長
│   │   ├── qa/                  # qa_agent（LLM 質檢）、callcompliance（關鍵字）、題組載入
│   │   └── utils/               # GCS／本機儲存抽象、log、歷史紀錄、鎖
│   ├── templates/               # 輸入範本 xlsx
│   ├── Dockerfile · docker-compose.yml · requirements.txt · .env.example
├── whisper-service/             # STT 微服務（FastAPI + Whisper + GPU 排隊）
│   ├── app/                     # main.py（API）、transcribe.py、split.py、job_store.py
│   └── Dockerfile · docker-compose.yml · requirements.txt
└── on-premise-llm/              # vLLM + Gemma-3-27B
    ├── Dockerfile · docker-compose.yml · test.ipynb
    └── README.md
```

## 隱私與安全

- 錄音和逐字稿含有客戶個資。`data/`、`logs/`、`.env*`（`.env.example` 除外）、憑證、模型與 vendor 檔案都已列在 `.gitignore`。
- `templates/audioitem_sample.xlsx` 的 `audio_id` 是虛構的值，格式和真實資料一樣，但不對應任何真實的人。
- 如果要做到資料完全不出內網：STT 用 whisper-service，LLM 用 on-premise-llm，並維持 `USE_GCS=false`。

## 已知限制

- **TLS 驗證被關閉**：`qa_agent`、`azure_transcribe`、`serve.py`、`utils/gcs.py` 為了配合公司 proxy，關掉了憑證驗證。在不受信任的網路部署前，請改成掛載 CA bundle。
- 登入只有單一組帳密，存在環境變數裡，沒有角色權限。
- whisper-service 的 Dockerfile 固定使用 PyTorch nightly（CUDA 12.8），目的是支援較新的 GPU；其他環境可以改用穩定版。
- 目前沒有自動化測試；`app/ui/web.py` 有 4000 多行，之後會再拆分。

## 授權

本 repo 目前**未指定開源授權**，保留所有權利。

第三方元件依各自的授權使用，這些檔案都不在 repo 內：

| 元件 | 授權 |
|---|---|
| [Gemma](https://ai.google.dev/gemma/terms) | Gemma Terms of Use |
| [Whisper](https://github.com/openai/whisper) | MIT |
| [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 |
| [FFmpeg](https://ffmpeg.org/legal.html) | GPL build |
