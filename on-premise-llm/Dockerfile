FROM vllm/vllm-openai:latest

ARG INSTALL_LOCAL_TRANSFORMERS=0
ARG TRANSFORMERS_ASSET=transformers-4.57.3

RUN apt-get update && \
    apt-get install -y ca-certificates && \
    rm -rf /var/lib/apt/list/* && \
    apt-get clean

RUN python3 -m pip install --upgrade pip --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org

COPY assets /tmp/assets
RUN if [ "$INSTALL_LOCAL_TRANSFORMERS" = "1" ]; then \
    cd /tmp/assets/${TRANSFORMERS_ASSET} && \
    pip3 install --no-cache-dir --no-build-isolation --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org .; \
    fi && \
    rm -rf /tmp/assets

# 手動下載所需模型放在 models/ 裡
RUN mkdir -p /mnt/model
COPY /models/gemma-3-27b-it-qat-compressed-tensors /mnt/model/gemma-3-27b-it-qat-compressed-tensors

WORKDIR /workspace
