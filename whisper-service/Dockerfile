FROM python:3.12.16-slim

# 設定工作目錄
WORKDIR /app

# 設定環境變數
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# 安裝系統工具 (包含 ffmpeg)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    build-essential && \
    rm -rf /var/lib/apt/lists/*

# 複製並安裝 requirements
COPY requirements.txt .

# 1. 先安裝 requirements.txt 中的相依套件 (使用 PyPI 官方源，若裝上普通 torch 會在下一步被覆蓋)
RUN pip install --no-cache-dir --trusted-host pypi.org --trusted-host files.pythonhosted.org --default-timeout 1000 -r requirements.txt

# 2. 強制安裝/升級 PyTorch、torchvision、torchaudio 至 CUDA 12.8 Nightly 版本 (覆蓋任何普通版 torch)
RUN pip install --no-cache-dir --trusted-host pypi.org --trusted-host files.pythonhosted.org --trusted-host download.pytorch.org --trusted-host download-r2.pytorch.org --trusted-host pypi.nvidia.com --default-timeout 1000 --pre https://download-r2.pytorch.org/whl/nightly/cu128/torch-2.12.0.dev20260407%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl torchvision==0.27.0.dev20260407+cu128 torchaudio==2.11.0.dev20260407+cu128 --index-url https://download.pytorch.org/whl/nightly/cu128

# 3. 獨立安裝 openai-whisper (使用 --no-deps 避免與 PyTorch CUDA 12.8 內建的 triton 3.7+ 發生版本衝突)
RUN pip install --no-cache-dir --trusted-host pypi.org --trusted-host files.pythonhosted.org --default-timeout 1000 openai-whisper==20231117 --no-deps --no-build-isolation




# 複製專案程式碼
COPY . .

# 開放所需通訊埠
EXPOSE 9001

# 啟動應用程式
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9001"]
