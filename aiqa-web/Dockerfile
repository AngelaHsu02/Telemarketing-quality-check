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

# 安裝專案相依套件
RUN pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --default-timeout 1000 -r requirements.txt

# 複製專案程式碼
COPY . .

# 開放所需通訊埠 (Streamlit & File Server)
EXPOSE 8501
EXPOSE 8503

# 啟動應用程式
CMD ["python", "app/main.py"]
