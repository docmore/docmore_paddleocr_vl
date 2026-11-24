# docmore-paddleocr-vl

PaddleOCR-VL 文档转换：PDF/图片 -&gt; Markdown/HTML/Docling。

两阶段流水线：

1. **版面检测** — PP-DocLayoutV3 ONNX（25 类版面元素）；
2. **逐块 VLM 抽取** — OpenAI 兼容端点，按类型短提示（`OCR:` / `Table Recognition:` / `Formula Recognition:` / ...）；
3. **后处理与组装** — 公式归一化、重复截断、OTSL-&gt;HTML、Markdown 合并。

大模型推理通过 OpenAI 兼容 client 调用远程端点（默认
`http://10.3.1.16:8113/v1`，model `paddleocr-vl-1.6-doc`）。PDF
渲染与文件类型识别复用 `docmore-utility`（PyMuPDF + Magika）。

## 安装

```bash
pip install -e .            # 核心包（VLM 抽取 + PDF + Markdown）
pip install -e ".[layout]"  # + ONNX 版面检测（onnxruntime / opencv / shapely）
pip install -e ".[docling]"  # + DoclingDocument 导出
```

## 用法

```bash
# CLI
docmore-paddleocr-vl doc.pdf out/
python -m docmore.paddleocr_vl doc.pdf out/ --page-range 1-3

# 库
from docmore.paddleocr_vl import convert
convert("doc.pdf", "out/")
```

## 配置

所有默认值可通过环境变量、`.env` 或 `local.env` 覆盖（pydantic-settings，
相对于**当前工作目录**查找）。优先级：

```
真实环境变量  >  local.env  >  .env  >  代码默认值
```

仓库提供 `.env.example`，复制为 `.env` 作为共享配置，`local.env` 放本机私有覆盖：

```bash
cp .env.example .env
```

```ini
VLM_BACKEND=llama-cpp-server        # 或 vllm-server
OPENAI_API_BASE=http://127.0.0.1:8113/v1
OPENAI_MODEL_NAME=paddleocr-vl-1.6-doc  # 仅支持 6 个 <prefix>-<mode> 别名
USE_LAYOUT_DETECTION=true          # false 则整页作为一个 OCR 块
LAYOUT_THRESHOLD=0.3
MAX_OUTPUT_TOKENS=4096
```

> 这两个文件都不会被 git 跟踪；在包根目录启动时自动加载，换目录运行请显式 `export`
> 或设置 `LAYOUT_MODEL_DIR` 等相对路径。

## 多模式流水线

模型名**只能是**下列 6 个别名之一，后缀选择流水线模式（也可用
`PIPELINE_MODE` / `--mode` 强制指定）：


| model 名                    | pipeline 行为                         | 最终 prompt              |
| -------------------------- | ----------------------------------- | ---------------------- |
| `paddleocr-vl-1.6-doc`     | 完整两阶段（PP-DocLayoutV3 版面 + VLM）      | 按块标签派生                 |
| `paddleocr-vl-1.6-table`   | 整图单块                                | `Table Recognition:`   |
| `paddleocr-vl-1.6-text`    | 整图单块                                | `OCR:`                 |
| `paddleocr-vl-1.6-formula` | 整图单块                                | `Formula Recognition:` |
| `paddleocr-vl-1.6-seal`    | 整图单块 + use\_seal\_recognition=True  | `Seal Recognition:`    |
| `paddleocr-vl-1.6-chart`   | 整图单块 + use\_chart\_recognition=True | `Chart Recognition:`   |


其余模型名（如 `paddleocr-vl`、`PaddleOCR-VL-1.6-GGUF.gguf`）**不再接受**：
HTTP 服务返回 404 `model_not_found`，CLI / 库抛 `ValueError`（需要时可改用
`PIPELINE_MODE` / `--mode` 显式指定模式）。HTTP 请求不传 `model` 时等价于
`paddleocr-vl-1.6-doc`。注意：模式只是**客户端**的流程选择器——VLM 端点收到的是按
模式选定的 prompt，端点本身无需注册对应别名。

```bash
# 显式指定模式
docmore-paddleocr-vl doc.pdf out/ --mode seal
# 或通过模型名后缀
OPENAI_MODEL_NAME=paddleocr-vl-1.6-table docmore-paddleocr-vl doc.pdf out/
```

## 后端


| 后端                 | 图像格式 | 说明                                                                                    |
| ------------------ | ---- | ------------------------------------------------------------------------------------- |
| `llama-cpp-server` | PNG  | `extra_body` 透传 `top_k` / `min_p` / `repeat_penalty` / `seed` / `skip_special_tokens` |
| `vllm-server`      | JPEG | `extra_body` 透传 `mm_processor_kwargs` (min/max pixels) / `skip_special_tokens`        |


重试策略：每次重试升高温度（`min(T + 0.2·attempt, 0.8)`），检测到退化为
重复 token 则重试（navidc 约定）。

## HTTP 服务（OpenAI 兼容）

内置 OpenAI Chat Completions 兼容服务：任意 OpenAI SDK 客户端把本包当作
"OCR 模型"直接调用（图片进、Markdown 出）。`model` 别名选择流水线行为
（同上表）。只接受这 6 个别名：不传 `model` 默认 `paddleocr-vl-1.6-doc`；
传其他名字返回 `404 model_not_found`。

```bash
pip install -e ".[server]"   # + fastapi / uvicorn / httpx

docmore-paddleocr-vl-serve --port 8110
# 或: python -m docmore.paddleocr_vl.server
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8110/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="paddleocr-vl-1.6-table",     # 别名选模式
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_uri}},
    ]}],
)
print(resp.choices[0].message.content)   # Markdown
```

路由：


| 方法   | 路径                                            | 说明                                                     |
| ---- | --------------------------------------------- | ------------------------------------------------------ |
| POST | `/v1/chat/completions`（+ `/chat/completions`） | 图片（`image_url`，data URI 或 http(s)）→ Markdown；支持多图逐页拼接  |
| GET  | `/v1/models`                                  | 固定返回 6 个别名                                             |
| GET  | `/health`                                     | `status` / `backend` / `upstream` / `layout_available` |


响应在标准 OpenAI 形状之上附加可选 `docmore` 扩展：请求体带
`"docmore": {"return": ["blocks", "images"]}` 时返回逐块中间结果与裁剪图
（base64）。部分页失败返回 200 + 占位注释 + `X-Docmore-Partial: 1`；全部
失败为 502。错误统一 OpenAI error envelope。

服务端配置（环境变量前缀 `PADDLEOCR_VL_SERVER_`，可写入 `.env` / `local.env`）：
`PADDLEOCR_VL_SERVER_HOST` / `_PORT`（默认 0.0.0.0:8110）、`_API_KEYS`
（Bearer 鉴权白名单，空 = 开放）、`_MAX_PAGES`（32）、`_MAX_IMAGE_BYTES`
（25 MiB）、`_MAX_CONCURRENT`（4）。上游 VLM 配置沿用 `OPENAI_API_BASE`
等核心设置；ONNX 版面模型按 `LAYOUT_MODEL_DIR`（相对 cwd）查找。


# 1. 同步依赖（server 服务需要 server extra；本地版面检测还要 layout extra）
  uv lock && uv sync --extra server --extra layout

  # 2. 启动 OpenAI 兼容服务（默认 0.0.0.0:8110）
  uv run python -m docmore.paddleocr_vl.server

  几点说明：

  用 python -m 而不是脚本入口。 虽然项目注册了 docmore-paddleocr-vl-serve 命令，理论上 uv run docmore-paddleocr-vl-serve
  也行，但你这台机器有已知的 uv trampoline 坑（跑 uv run pytest 会报 failed to canonicalize script
  path，脚本入口命令同样会中招），所以统一用 uv run python -m docmore.paddleocr_vl.server，它内部就是调 serve 命令，支持同样的参数。

  常用参数和配置（优先级：CLI 参数 > 环境变量 > local.env > .env）：

  # CLI 参数
  uv run python -m docmore.paddleocr_vl.server --port 8110 --max-concurrent 4
  uv run python -m docmore.paddleocr_vl.server --api-key <token>   # 开启 Bearer 鉴权，可重复

  # 上游 VLM 端点（Settings，无前缀）
  export OPENAI_API_BASE=http://10.3.1.16:8113/v1
  export OPENAI_MODEL_NAME=paddleocr-vl-1.6-doc
  export VLM_BACKEND=llama-cpp-server   # 或 vllm-server

  # 服务自身配置（ServeSettings，NAVIDC 那套是 NAVIDC_SERVER_*，这里是这个前缀）
  export PADDLEOCR_VL_SERVER_PORT=8110
  export PADDLEOCR_VL_SERVER_MAX_CONCURRENT=4

  注意 uv.lock 还没重新生成。 前面几轮 uv lock 一直没跑成，lock 里 docmore-utility 还指向本地 wheel 绝对路径——uv sync 之前必须先 uv
  lock，否则同步会失败。

  版面模型的提醒。 启动时如果找不到 models/PP-DocLayoutV3-onnx/inference.onnx（它是相对当前工作目录找的），会打一条 warning 并把 doc
  模式降级为整页 OCR。在项目根目录下启动就没事；换了目录就设
  LAYOUT_MODEL_DIR=/d/Projects/docmore-projects/docmore_paddleocr_vl/models/PP-DocLayoutV3-onnx。

  启动后验证一下服务通了：

  curl http://localhost:8110/v1/models

  应该返回 paddleocr-vl-1.6-doc / -table / -text 等模型别名列表（前缀由 PADDLEOCR_VL_SERVER_MODEL_PREFIX 控制）。