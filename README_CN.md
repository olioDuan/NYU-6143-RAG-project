<div align="center">

# CiteDeck

**在本地对 PDF 课件进行可溯源问答与自测。**

每个回答都能追溯到具体的那一页：`(Lec 05, Slide 11)`。

[English](README.md) | **简体中文**

[![CI](https://github.com/olioDuan/CiteDeck/actions/workflows/ci.yml/badge.svg)](https://github.com/olioDuan/CiteDeck/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![FAISS](https://img.shields.io/badge/vector%20store-FAISS-008080)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20DeepSeek--R1-536AF5)
![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)

<img src="docs/assets/demo_qa_citations.png" width="760" alt="带页级引用的回答">

</div>

---

CiteDeck 把一个文件夹里的课件或演示 PDF 变成一个在你自己电脑上运行的学习助手：先检索最相关的幻灯片，
**只**依据这些幻灯片作答、每句话都标注出处，然后基于同一段上下文出一道选择题，帮你检验是否真的掌握。

## 亮点

- **完全本地运行**：Embedding（`all-MiniLM-L6-v2`）、FAISS 索引和大模型（通过 [Ollama](https://ollama.com)
  运行的 `deepseek-r1:8b`）都在本机执行，无需任何云端 API Key；唯一的联网是首次下载模型。
- **页级引用**：一页幻灯片就是一个检索单元，每段检索结果都唯一对应一个 `(课件, 页码)`，模型被要求逐句引用。
- **主动回忆式自测**：第二次调用模型，基于同一检索上下文生成一道 A–D 选择题、正确答案和带引用的解析。
- **检索前置拦截**：`test`、`how to make a pizza` 这类输入在调用模型前就被拒绝；课件未覆盖的问题不会生成自测题。
- **内置诊断工具**：Recall@K 检索评测与 Embedding 空间的二维 PCA 图，命令行和 Web 界面中都可使用。

## 工作原理

```mermaid
flowchart LR
    subgraph Indexing["离线建索引"]
        A["PDF 课件<br/>data/slides/"] --> B["加载与清洗<br/>一页 = 一个 chunk"]
        B --> C["Embedding<br/>all-MiniLM-L6-v2"]
        C --> D[("FAISS 索引<br/>data/indexes/")]
    end

    subgraph Online["在线问答"]
        E["用户提问<br/>(Gradio)"] --> F{"有效性校验"}
        F -- 有效 --> G["Top-k 检索"]
        D -.-> G
        G --> H["带来源标记的上下文<br/>[Source: Lec X, Slide Y]"]
        H --> I["deepseek-r1:8b<br/>(Ollama)"]
        I --> J["带引用的回答<br/>+ 自测题"]
        F -- 无效 --> K["礼貌拒答<br/>不调用模型"]
    end

    subgraph Diagnostics["诊断评测"]
        L["标注问题集<br/>data/benchmarks/"] --> G
        G --> M["Recall@K + CSV"]
        C --> N["PCA 可视化"]
    end
```

更多细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 快速开始

**前置条件**：Python 3.10+ 与 [Ollama](https://ollama.com/download)。

```bash
ollama pull deepseek-r1:8b          # 仅需一次，约 5 GB

git clone https://github.com/olioDuan/CiteDeck.git
cd CiteDeck
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

citedeck index    # 为 data/slides/ 中自带的两份示例课件建索引
citedeck serve    # 在 http://127.0.0.1:7860 打开 Web 界面
```

可以试着问 *"What is the gradient descent update rule?"*。想用自己的资料，把 PDF 放进 `data/slides/`
（或用 `CITEDECK_SLIDES_DIR` 指向其他目录），再运行一次 `citedeck index` 即可。

> 第一次 `index` 会从 Hugging Face 下载 Embedding 模型（约 90 MB）。
> 运行 `serve` 前请确认 Ollama 已启动（`ollama serve` 或打开桌面应用）。

## 使用方法

| 命令 | 作用 |
| :-- | :-- |
| `citedeck index` | 解析幻灯片目录中的全部 PDF 并构建 FAISS 索引 |
| `citedeck serve [--host H] [--port P] [--share]` | 启动 Gradio 界面（Chat / PCA Maps / Evaluation 三个标签页） |
| `citedeck eval [-k 1 3 5 10]` | 在标注问题集上计算课程级 Recall@K，输出 CSV |
| `citedeck viz` | 绘制幻灯片 Embedding 的 PCA 图，输出 PNG |

每个命令都有对应的 `make` 目标（`make index`、`make serve` 等），运行 `make help` 查看全部。

### 配置

配置来自环境变量或 `.env` 文件（`cp .env.example .env`）。

| 变量 | 默认值 | 说明 |
| :-- | :-- | :-- |
| `CITEDECK_SLIDES_DIR` | `data/slides` | 待索引的 PDF 目录 |
| `CITEDECK_INDEX_NAME` | `default_faiss` | 索引名（位于 `CITEDECK_INDEX_DIR`，默认 `data/indexes`） |
| `CITEDECK_DOMAIN_NAME` | `the course covered by these slides` | 填入系统提示词中的领域名称 |
| `CITEDECK_LLM_MODEL` | `deepseek-r1:8b` | Ollama 中可用的任意对话模型 |
| `CITEDECK_EMBED_MODEL` | `all-MiniLM-L6-v2` | 任意 sentence-transformers 模型 |
| `CITEDECK_TOP_K` | `8` | 每个问题检索的幻灯片数 |
| `CITEDECK_QUIZ_ENABLED` | `true` | 是否在回答后附加自测题 |
| `CITEDECK_STRIP_HEADER_PATTERNS` | *（空）* | 需要从幻灯片中去除的页眉/页脚文字，逗号分隔 |
| `CITEDECK_EVAL_QUESTIONS` | `data/benchmarks/sample_eval_questions.json` | `eval` 使用的问题集 |

文件名形如 `Lecture03.pdf`、`Lec3_intro.pdf` 的课件会被引用为 `Lec 3`；其他文件名则直接以文件名引用。
也可以用 `CITEDECK_ENV_FILE=path/to/file.env` 一次加载整套配置。

## 案例：一门 15 讲的机器学习课程

CiteDeck 最初是一门研究生机器学习课程的课程项目，语料为 15 讲课件（清洗后共 835 页）。
这些课件不随仓库分发；复现所需的配置和评测数据见 [`configs/ml-course.env`](configs/ml-course.env)
与 [`data/benchmarks/`](data/benchmarks/)。

**检索效果**：在 15 道人工标注的考试风格问题上，课程级 Recall@K 为：

| K | 1 | 3 | 5 | 10 |
| :-- | :--: | :--: | :--: | :--: |
| Recall@K | 0.933 (14/15) | 1.000 | 1.000 | 1.000 |

这只是一个小规模的合理性检验，不是正式基准：它衡量的是"检索结果中是否出现了*正确那一讲*的幻灯片"，
而不是精确命中某一页或最终答案是否正确。方法与复现步骤见 [docs/EVALUATION.md](docs/EVALUATION.md)。

**Embedding 空间**：同一讲的幻灯片聚在一起，各讲的中心点大致沿课程大纲顺序排列：

<p align="center">
  <img src="docs/assets/pca_slides.png" width="49%" alt="幻灯片 Embedding 的 PCA">
  <img src="docs/assets/pca_deck_centers.png" width="45%" alt="各讲中心点的 PCA">
</p>

<details>
<summary><b>更多截图</b>（来自最初的课程部署版本）</summary>
<br>

| 带引用解析的自测题 | 公式类问题（LaTeX 渲染） |
| :--: | :--: |
| <img src="docs/assets/demo_self_quiz.png" width="420"> | <img src="docs/assets/demo_formula.png" width="420"> |
| **无关问题** | **无效输入（`test`）** |
| <img src="docs/assets/demo_guardrail_offtopic.png" width="420"> | <img src="docs/assets/demo_guardrail_invalid.png" width="420"> |
| **PCA Maps 标签页** | **Evaluation 标签页** |
| <img src="docs/assets/ui_pca_tab.png" width="420"> | <img src="docs/assets/ui_eval_tab.png" width="420"> |

</details>

## 已知局限

v1 只做了工程化重构，以下问题是已知并有意保留的：

- **拦截词表偏向机器学习**：无关问题检测基于关键词启发式；换成其他学科时，较短的问题可能被误拒，
  后续会改为根据语料自动生成词表。
- **仅支持文本**：不解析图表、示意图或扫描版幻灯片（没有 OCR 或视觉模型）。
- **单轮对话**：聊天历史尚未传给模型。
- **引用依赖模型遵守指令**：提示词要求引用，但生成后没有做校验。
- **页码从 0 开始**：引用使用 PyMuPDF 的页索引，所以 `Slide 11` 实际是 PDF 的第 12 页。

## 路线图

- [x] v1.0：可安装的 Python 包、CLI、配置化、测试与 CI
- [ ] 基于语料的问题拦截（从已索引课件中自动提取词表）
- [ ] 混合检索（BM25 + 向量，RRF 融合）与 Cross-Encoder 重排
- [ ] 多轮对话与查询改写；流式输出
- [ ] 页级与答案级评测（MRR/nDCG、忠实度）
- [ ] 可插拔的模型后端（Ollama、OpenAI 兼容接口、vLLM）
- [ ] 迁移出已停止维护的 `langchain-community` 集成

## 项目结构

```text
src/citedeck/
├── config.py           # 从环境变量 / .env 读取配置
├── cli.py              # `citedeck` 命令
├── ingestion/          # PDF 加载与清洗、Embedding、FAISS 索引
├── rag/                # 问题拦截、检索、提示词、回答与自测题生成
├── evaluation/         # Recall@K 评测、PCA 可视化
└── ui/gradio_app.py    # Web 界面
data/
├── slides/             # 你的 PDF（自带两份示例课件）
├── benchmarks/         # 标注问题集与案例的评测结果
├── indexes/            # 运行时生成，不纳入 git
└── artifacts/          # 生成的图表与 CSV，不纳入 git
```

## 开发

```bash
pip install -e ".[dev]"
make lint test     # ruff + pytest，无需 Ollama 或下载模型
```

参见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

[Apache-2.0](LICENSE)。© [Wenbo (Alfred) Duan](https://github.com/olioDuan)。
