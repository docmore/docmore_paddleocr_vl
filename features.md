# PaddleOCR-VL 模型特性总结

> 对象：[PaddleOCR-VL](https://baike.baidu.com/item/PaddleOCR-VL/67261528)（百度 2025-10-16 发布的 0.9B 文档解析 VLM，文心 4.5 衍生）及其 1.6 版，即本库 `docmore-paddleocr-vl` 封装的底层模型。本仓库实现：本地 ONNX 版面检测 + 远程 OpenAI 兼容 VLM 抽取的两阶段流水线，**不含 VLM 权重**。
> 证据标注：**[代码]** = 本仓库实现中可直接验证；**[上游]** = 官方/模型卡/论文资料（经检索，未逐条核对原文）；**[存疑]** = 二手资料说法不一。
> 注意：上游资料多为"PaddleOCR-VL 1.0（配 PP-DocLayoutV2）"与"PaddleOCR-VL-1.6（配 PP-DocLayoutV3）"两个代次；本仓库代码对应 **1.6 代次**（别名前缀 `paddleocr-vl-1.6`，版面模型 PP-DocLayoutV3）。

## 1. 概述

- PaddleOCR-VL 是百度开源的**两阶段协同式文档解析模型**：阶段 1 版面检测（元素分类 + 阅读顺序预测），阶段 2 细粒度识别（文本/表格/公式/图表），总参数量 **0.9B** **[上游]**
- 结构：NaViT 风格动态分辨率视觉编码器 + **ERNIE-4.5-0.3B** 轻量语言解码器 **[上游]**
- 本仓库形态：Python 库 + CLI + FastAPI 服务（`/v1/parse`、`/v1/chat/completions`、`/v1/models`、`/health`）；版面检测**本地跑**（onnxruntime），识别阶段转发**远程** OpenAI 兼容端点 **[代码：`README.md`、`layout.py`、`model/client.py`]**
- 是 docmore_server 网关的**默认注册模型**（`paddleocr-vl-1.6-doc`），三家中唯一经网关稳定可用的（chandra2-ocr 恒 500、navidc 未注册） **[代码：docmore_server 网关]**

## 2. 支持的语种

- **上游官方：109 种语言** **[上游]**（本仓库无任何语种字段可佐证）
- 仓库内**无语种概念**：`/v1/models` 每条仅 `id/object/owned_by` 三字段，全仓搜 `supported_languages` 零命中；`language:"auto"` 请求参数接受但不生效 **[代码：`server/app.py:147-156`、`server/parse_schema.py:33`]**
- 唯一带语种倾向的代码是 CJK 判定（换行保留启发式，仅覆盖汉字区）与中文序号标题识别 **[代码：`content.py:14-15`、`markdown.py:70-71`]**
- 与另两家对比：chandra 官方 90+ 语种（有子项基准 77.8%），navidc 无语种声明——PaddleOCR-VL 的 109 语种是**唯一有官方数字**的 **[上游]**

## 3. 能力清单

| 能力 | 支持 | 说明（依据） |
|---|---|---|
| **文本** | ✅ | 版面标签 text / vertical_text / abstract / content / reference_content 等，prompt 兜底 `OCR:`；竖排文本独立类；换行保留 CJK/短行启发式；重复退化截断启发式 **[代码：`prompts.py:37`、`content.py:18-124`]** |
| **数学公式** | ✅ | 行内/块级公式分立标签（`inline_formula`/`display_formula`），另有 `formula_number` 公式编号独立类；prompt `Formula Recognition:`；LaTeX 归一化（`\(\)`→`$`、`\[\]`→`$$`、公式编号去 `$`），公式块先 cv2 自动裁白边 **[代码：`layout.py:29-33`、`prompts.py:35-36`、`content.py:51-65`]** |
| **表格** | ✅ 强 | VLM 输出 **OTSL** token 流（`<nl>/<fcel>/<ecel>/<lcel>/<ucel>/<xcel>`），本地解码出 rowspan/colspan HTML；**表格内嵌图**涂白画 `[F###]` 占位符喂 VLM、回填 `<img src=…>`；截断阈值放宽到 5000 字符 **[代码：`table.py:17-27`、`preprocess.py:90-156`、`model/__init__.py:293-300`]** |
| **印章/红章** | ⚠️ 默认关闭 | 版面有 `seal` 类（cls 20）+ prompt `Seal Recognition:`，但 **`USE_SEAL_RECOGNITION` 默认 False**——doc 模式下 seal 块不发 VLM；需开开关或用 `-seal` 专模式。且 doc 模式下即使识别出印章文本，Markdown 渲染成图片链接、**文本被丢弃**（统一 schema 里文本放 `content.caption` 保留） **[代码：`settings.py:62`、`prompts.py:33-34`、`markdown.py:97-99`、`server/parse.py:89-96`]**。上游 1.6 版把印章识别列为新增能力 **[上游]** |
| **手写体** | ❌ 未见证据 | 25 类版面标签无手写类，prompt 表无手写指令；手写只能被版面模型归入 text 后走通用 `OCR:`。设计文档 v4.0 要求的 `supports_handwriting` 能力字段本仓库未实现 **[代码：`layout.py:23-49` 全表无此标签；docmore_server/docs/ocr-api-design-v4.0.md:570 跨仓库]** |
| **Checkbox** | ❌ 未见证据 | 全仓 `checkbox` 零命中，版面/映射/prompt 三处均无 **[代码：`layout.py`、`prompts.py`、`server/parse.py:19-48`]** |
| **图表（Chart）** | ⚠️ 默认关闭 | 版面有 `chart` 类 + prompt `Chart Recognition:`，**`USE_CHART_RECOGNITION` 默认 False**；需开开关或用 `-chart` 专模式。Markdown 仅当无裁剪图时才输出文本 **[代码：`settings.py:61`、`prompts.py:31-32`、`markdown.py:97-101`]** |
| **图片描述** | ❌ | `image/header_image/footer_image` **显式不发 VLM**（prompt 函数直接 return None）；Markdown 输出**空 alt** 的图片链接；Docling 只 `add_picture`。图注只能靠 `figure_title` 邻近文字块单独成块（映射为 title） **[代码：`prompts.py:29-30`、`markdown.py:97-99`、`docling_bridge.py:115-130`]** |
| **化学公式** | ❌ 未见证据 | 全仓 `chem` 零命中（命中均为 `schema` 子串）；化学式与数学公式共用 `Formula Recognition:` + LaTeX **[代码：`prompts.py:35-36`]** |
| **代码** | ⚠️ 部分 | 版面有 `algorithm` 类（算法块），但**无专用 prompt**（走兜底 `OCR:`）；输出侧映射 `algorithm`→`content.code`、Docling 标 `CODE`；无 `code` 版面类（`parse.py:39` 的 code 映射永不可达） **[代码：`layout.py:25`、`prompts.py:37`、`server/parse.py:38-39`、`docling_bridge.py:140-145`]** |
| **版面布局** | ✅ 强 | **本地 PP-DocLayoutV3 ONNX**（123.9MB，不随仓库分发）输出 **25 类版面元素 + 像素级 mask → 四边形/多边形 bbox + 阅读顺序**：abstract / algorithm / aside_text / chart / content / display_formula / doc_title / figure_title / footer / footer_image / footnote / formula_number / header / header_image / image / inline_formula / number / paragraph_title / reference / reference_content / seal / table / text / vertical_text / vision_footnote **[代码：`layout.py:23-49`、`layout.py:506-571`]**；后处理链含 per-class NMS、包含判定、merge-mode 过滤、大图面积过滤、unclip、阅读顺序修正 **[代码：`layout.py:159-676`]** |
| **非平面文档** | ✅ | mask 实例分割 + 多边形框天然适应倾斜/弯曲/翻拍文档（对应上游 Real5 真实场景基准） **[上游]**（本仓库裁剪/多边形输出佐证 **[代码：`server/parse.py:113-114`]**） |

## 4. 架构：两阶段（本地检测器 + 远程 VLM）

- **阶段 1 —— 版面检测跑在本地**：PP-DocLayoutV3 导出的 ONNX 经 onnxruntime 推理（800×800 输入，取检测框 + mask 两路输出；Windows 优先 DirectML、Linux 优先 CUDA、兜底 CPU）。这是**传统检测器（DETR 族）而非 VLM**——与 chandra（版面由 VLM 生成）和 navidc（版面也由 VLM 生成）都不同：版面步骤不耗 VLM token、可本地/低成本运行 **[代码：`layout.py:756-819`、`layout.py:719-753`、`README.md:5-7`；DETR 架构说法 [上游]]**
- **阶段 2 —— 识别转发远程 OpenAI 兼容端点**：`openai.OpenAI` 薄封装，`VLM_BACKEND` 仅允许 `llama-cpp-server`（PNG）或 `vllm-server`（JPEG）两个后端并各自透传采样参数；**本仓库不做任何本地大模型推理**。默认端点 `http://10.3.1.16:8113/v1`、model `paddleocr-vl` **[代码：`model/client.py:102-125`、`settings.py:67-68`]**
- 逐块抽取线程池并发（默认 8 workers）；版面检测失败/关闭时整页降级为单块走 `OCR:` **[代码：`settings.py:77`、`model/__init__.py:146-178`]**
- 采样：temperature=0.0、top_p=1.0、seed=1、max_tokens 4096；重复 token 检测后升温重试（+0.2·attempt 封顶 0.8，最多 4 次） **[代码：`settings.py:71-78`、`model/client.py:193-218`]**
- **多模式**：模型名后缀选 pipeline（`-doc`/`-table`/`-text`/`-formula`/`-seal`/`-chart`），仅为**客户端**选择器，VLM 端点无需注册别名 **[代码：`mode.py:43-83`、`README.md:48-63`]**

## 5. 基准测试结果

- **本仓库内零基准数字**（无 docs/ 目录，README 数字均为配置限额） **[代码]**——以下全部来自上游检索资料：
- **PaddleOCR-VL 1.0（2025-10）**：OmniDocBench v1.5 综合 **92.6 全球第一**；**四项 SOTA**——文本识别 96.5（编辑距离 0.035）、公式 CDM 91.43、表格 TEDS 93.52、阅读顺序误差 0.043；超越 GPT-4o / Gemini-2.5 Pro / Qwen2.5-VL-72B；单张 A100 1881 token/s；训练样本 3000 万+ **[上游]**
- **PaddleOCR-VL-1.6（2026-05-28，arXiv:2606.03264）**：OmniDocBench v1.6 综合 **96.33** 新 SOTA；Real5-OmniDocBench **93.19**（扫描/弯折/屏幕拍照/光线/倾斜五大真实场景）；保持 0.9B 结构；技术点为欠优化区域精炼 + CPT-SFT-RL 渐进后训练；新增印章识别、文本 Spotting、图表识别 **[上游]**
- PP-DocLayoutV3：25 类（少数资料称 26 类 **[存疑]**）、实例分割 + 阅读顺序联合预测、超百页图像秒级 **[上游]**

## 6. 本库实现链路（docmore-paddleocr-vl）

```
PDF/图片 (docmore-utility: PyMuPDF 渲染 + Magika 类型识别)
  → 阶段1 本地 PP-DocLayoutV3 ONNX (25类 + mask→多边形 + 阅读顺序)
  → 建块 + 行合并 (merge-mode 表)
  → 阶段2 并发 VLM 抽取 (OCR:/Table Recognition:/Formula Recognition:/
     Seal Recognition:/Chart Recognition:，表内嵌图涂白占位)
  → 后处理 (OTSL→HTML / LaTeX 归一 / 重复截断截断 / 换行策略)
  → Markdown / middle_json / Docling / unified-parse/v1
```

- CLI：`docmore-paddleocr-vl doc.pdf out/`（`--page-range`、`--mode seal|chart|table|…`、`--no-layout-detection` 等，见 README）
- 服务化：`docmore-paddleocr-vl-serve`（默认 8110），`/v1/parse` 已实现但 **README 路由表漏列**；`docmore` 私有扩展（`"docmore": {"return":["blocks","images"]}`）；部分页失败返回 200 + `X-Docmore-Partial: 1` **[代码：`server/app.py:313-326`、`README.md:110-119`]**
- 服务限额：MAX_PAGES 32、单图 25MiB、并发 4 **[代码：`server/config.py:29-43`]**

## 7. 注意事项

- **ONNX 权重不随仓库分发**：`models/` 被 .gitignore 排除，需自备 `models/PP-DocLayoutV3-onnx/inference.onnx`（123.9MB），缺失即 FileNotFoundError，`/health` 的 `layout_available` 反映可用性 **[代码：`layout.py:777-779`、`app.py:162-166`]**
- **README 与代码默认值不一致**：README 写默认端点 `127.0.0.1:8000`、model `PaddleOCR-VL-1.6-GGUF.gguf`；代码实际 `10.3.1.16:8113` / `paddleocr-vl` **[代码：`settings.py:67-68` vs `README.md:11-12`]**
- **请求 options 多为摆设**：`output_format` / `include_bounding_boxes` / `language` / `pages` / `table_format` 接受但完全不生效（bbox 无条件输出；`include_lines` 自述未实现） **[代码：`server/app.py:403-405`、`server/parse.py:162`]**
- **流式不支持**：`stream=true` 直接 400（SSE 能力在 docmore_server 网关层，不在本库） **[代码：`server/app.py:330-339`]**
- **印章/图表是"可选模式"而非默认能力**：默认关闭，且 doc 模式 Markdown 输出会把 seal 文本覆盖成图片链接（统一 schema 里才保留 caption 文本） **[代码：见第 3 节]**
- **标题层级**：统一 schema 中 title 一律 level=1；Markdown 侧 `paragraph_title` 按中文/数字序号推层级 **[代码：`server/parse.py:53,78`、`markdown.py:70-71`]**
- 三家分工对照：**版面检测本地化/检测器路线 → PaddleOCR-VL 独有**（成本与速度优势）；**印章/图表** = 三家都有 prompt 层支持但 paddle 默认关；**手写/checkbox/图片描述/化学公式** 三家均无或仅 chandra 有（chandra 独有 checkbox/chem/图片描述）；**表格** 三家全强（OTSL 路线两家：navidc 与 paddleocr_vl 同构）

## 参考来源

- 本仓库：`README.md`、`src/docmore/paddleocr_vl/layout.py`、`prompts.py`、`constants.py`、`model/client.py`、`model/__init__.py`、`content.py`、`table.py`、`preprocess.py`、`markdown.py`、`docling_bridge.py`、`settings.py`、`mode.py`、`server/parse.py`、`server/app.py`、`server/parse_schema.py`、`server/config.py`
- 接口契约（跨仓库）：`D:/Projects/docmore-projects/docmore_server/docs/ocr-api-design-v4.0.md`
- 上游：[PaddleOCR-VL 百度百科](https://baike.baidu.com/item/PaddleOCR-VL/67261528)、[0.9B PaddleOCR-VL GPUStack 部署](https://www.cnblogs.com/gpustack/p/19154159)、[百度 PaddleOCR-VL 0.9B/109 语言详解](https://www.cnblogs.com/freedom-w/p/19162628)、[文心 4.5 衍生模型发布](https://baijiahao.baidu.com/s?id=1846239319258512933)、[PaddleOCR-VL-1.6 论文 arXiv:2606.03264](https://arxiv.org/abs/2606.03264)、[PaddleOCR-VL-1.6 96.33% SOTA](https://blog.csdn.net/F15348422570/article/details/161662350)、[PP-DocLayoutV3 25 类版面](https://blog.csdn.net/weixin_35886636/article/details/157446379)、[PP-DocLayoutV3 实例分割+阅读顺序](https://blog.csdn.net/weixin_28746213/article/details/156958263)
