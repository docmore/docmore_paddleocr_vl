# syntax=docker/dockerfile:1
# 构建上下文必须是工作区根目录 docmore-projects（本文件依赖同级的 docmore_utility 源码）：
#   docker build -f docmore_paddleocr_vl/Dockerfile -t docmore-paddleocr-vl:0.1.0 .
#
# 说明：uv.lock 中 docmore-utility 指向 Windows 绝对路径的本地 wheel，容器内不可用，
# 因此镜像内改用 pip 从 ../docmore_utility 源码安装；其余依赖按 pyproject extras 解析。

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 先装 docmore-utility（本地源码，含 magika extra），再装本包，层缓存更友好
COPY docmore_utility/ /build/docmore_utility/
RUN pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
        "/build/docmore_utility[magika]" \
 && rm -rf /build

COPY docmore_paddleocr_vl/ ./
RUN pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
        ".[layout,server,detect,docling]"

# ONNX 版面模型随镜像分发；如需替换，挂载新目录后覆盖此环境变量
ENV LAYOUT_MODEL_DIR=/app/models/PP-DocLayoutV3-onnx

RUN useradd --create-home appuser \
 && chown -R appuser:appuser /app
USER appuser

EXPOSE 8110

# OpenAI 兼容服务，绑定 0.0.0.0:8110（可用 PADDLEOCR_VL_SERVER_* 环境变量覆盖）
CMD ["docmore-paddleocr-vl-serve"]
