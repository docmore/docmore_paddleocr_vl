"""docmore_paddleocr_vl -- PaddleOCR-VL 文档转换。

两阶段流水线：

1. **版面检测**（PP-DocLayoutV3 ONNX，25 类版面元素）-> LayoutBox 列表；
2. **逐块 VLM 抽取**（OpenAI 兼容端点，按类型短提示）-> 文本 / OTSL / LaTeX；
3. **后处理与组装**（公式归一化、重复截断、OTSL->HTML、Markdown 合并）。

大模型推理通过 OpenAI 兼容 client 调用远程端点（默认
``http://127.0.0.1:8000/v1``，model ``PaddleOCR-VL-1.6-GGUF.gguf``），
PDF 渲染与文件类型识别复用 ``docmore_utility``。

用法（库）::

    from docmore.paddleocr_vl import convert
    convert("doc.pdf", "out/")

用法（CLI）::

    pip install docmore-paddleocr-vl
    docmore-paddleocr-vl doc.pdf out/
    # 或: python -m docmore.paddleocr_vl doc.pdf out/
"""

__version__ = "0.1.0"


def __getattr__(name):
    """Lazily expose the public API without importing heavy deps up front."""
    if name == "convert":
        from docmore.paddleocr_vl.api import convert

        return convert
    if name == "to_docling_document":
        from docmore.paddleocr_vl.docling_bridge import to_docling_document

        return to_docling_document
    if name == "main":
        from docmore.paddleocr_vl.cli import main

        return main
    if name == "InferenceManager":
        from docmore.paddleocr_vl.model import InferenceManager

        return InferenceManager
    if name == "resolve_pipeline_mode":
        from docmore.paddleocr_vl.mode import resolve_pipeline_mode

        return resolve_pipeline_mode
    if name == "create_app":
        from docmore.paddleocr_vl.server.app import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "convert",
    "to_docling_document",
    "InferenceManager",
    "resolve_pipeline_mode",
    "create_app",
    "main",
    "__version__",
]
