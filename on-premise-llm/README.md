# on-premise-llm

用 [vLLM](https://github.com/vllm-project/vllm) 在本地部署 **Gemma-3-27B (QAT, compressed-tensors)**，提供 OpenAI 相容的 `/v1/chat/completions` API，給 AIQA 的 AI 質檢使用。

## 需求

- Docker、Docker Compose
- NVIDIA GPU 與 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
- 建議 24 GB 以上 VRAM
- 約 30 GB 磁碟空間（模型 17 GB + image）

## 準備檔案

模型和 transformers 原始碼都不放在 repo 裡，請手動下載後放到下面的位置：

```text
on-premise-llm/
├── models/
│   └── gemma-3-27b-it-qat-compressed-tensors/   # 必要：從 Hugging Face 下載
└── assets/
    └── transformers-4.57.3/                     # 選用：只有要覆蓋 image 內建 transformers 時才需要
```

```bash
# 需要先在 Hugging Face 同意 Gemma 授權
huggingface-cli download gaunernst/gemma-3-27b-it-qat-compressed-tensors \
  --local-dir models/gemma-3-27b-it-qat-compressed-tensors
```

> 權重來源是 [`gaunernst/gemma-3-27b-it-qat-compressed-tensors`](https://huggingface.co/gaunernst/gemma-3-27b-it-qat-compressed-tensors)，由 Google 官方的 QAT q4_0 轉成 compressed-tensors 格式。資料夾名稱要和 `docker-compose.yml` 的 `--model` 參數一致。

## 建置與啟動

```bash
docker network create aiqa_net          # 只需要建立一次，三個服務共用
docker compose build                    # 預設使用 image 內建的 transformers
# 如果要強制使用本地的 transformers-4.57.3：
# docker compose build --build-arg INSTALL_LOCAL_TRANSFORMERS=1
docker compose up -d
```

## 測試

```bash
curl http://localhost:8000/v1/models

curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "/mnt/model/gemma-3-27b-it-qat-compressed-tensors",
        "messages": [{"role": "user", "content": "請用 50 字介紹你自己"}],
        "temperature": 0.7,
        "max_tokens": 256
      }'
```

也可以直接執行 [`test.ipynb`](test.ipynb)。

## vLLM 參數

參數在 `docker-compose.yml` 的 `command` 裡。

| 參數 | 目前值 | 說明 |
|---|---|---|
| `--gpu-memory-utilization` | `0.62` | 預留 VRAM 給同一張 GPU 上的 whisper-service（它需要約 9 GB） |
| `--max-model-len` | `3072` | 最大序列長度；AIQA 的分段質檢（chunked QA）就是依照這個上限切段 |
| `--max-num-seqs` | `1` | 同時處理的請求數 |
| `--dtype` | `bfloat16` | |
| `--enforce-eager` | — | 關閉 CUDA graph，省 VRAM |
| `--language-model-only` | — | 只載入文字模型，不載入 vision tower |

環境變數 `TRANSFORMERS_OFFLINE=1`、`HF_DATASET_OFFLINE=1` 會強制離線，不會連網下載。

## 疑難排解

| 症狀 | 處理 |
|---|---|
| CUDA OOM | 調低 `--gpu-memory-utilization` 或 `--max-model-len`；用 `nvidia-smi` 確認有沒有其他程序佔用 GPU |
| 模型載入失敗 | 確認 `models/` 底下的檔案完整，資料夾名稱和 `--model` 一致 |
| 容器起不來 | 確認 NVIDIA Container Toolkit 已安裝，驅動支援 image 的 CUDA 版本 |

```bash
docker compose logs -f on-premise-llm
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 1
```
