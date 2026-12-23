<div align="center">

# CiteDeck

**向你的幻灯片提问，答案会告诉你出自哪一页。**

[English](README.md) | **简体中文**

[![CI](https://github.com/olioDuan/CiteDeck/actions/workflows/ci.yml/badge.svg)](https://github.com/olioDuan/CiteDeck/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

<img src="docs/assets/chat.png" width="860" alt="左侧是回答，右侧是它引用的那一页幻灯片">

</div>

CiteDeck 给一个文件夹里的 PDF 幻灯片建索引，再用本地大模型回答相关问题。模型被要求在每句话后面
标出处，例如 `(Lec 02, Slide 3)`。CiteDeck 会拿这些引用去核对当时给模型看的幻灯片，把被引用的
那几页显示在旁边；如果模型引用了它根本没看过的页，会直接提醒你。

回答之后还有一道同一内容的选择题，答案默认折叠，点开才显示。

可以接着追问，比如“为什么？”“那什么时候不该用？”。CiteDeck 会先补全成完整的问题，告诉你它是怎么理解的，
再重新检索一遍幻灯片。

所有东西都在你自己的电脑上跑：大模型用 [Ollama](https://ollama.com)，向量用 `all-MiniLM-L6-v2`，
检索用 FAISS。模型下载完之后，幻灯片和问题都不会离开本机。

## 快速开始

需要 Python 3.10+ 和 [Ollama](https://ollama.com/download)。

```bash
ollama pull deepseek-r1:8b          # 约 5 GB

git clone https://github.com/olioDuan/CiteDeck.git
cd CiteDeck
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

citedeck index    # 给 data/slides/ 里的示例幻灯片建索引
citedeck serve    # http://127.0.0.1:7860
```

可以先问 *"What is the gradient descent update rule?"* 或 *"What does detached HEAD mean?"*。

换成自己的幻灯片：把 PDF 放进 `data/slides/`（或用 `CITEDECK_SLIDES_DIR` 指到别的文件夹），再跑一次
`citedeck index`。`Lecture03.pdf`、`Lec3_intro.pdf` 这类文件名会被引用为 `Lec 03`、`Lec 3`，其他的
直接用文件名。只读取文字，扫描版 PDF 需要先做 OCR。

## 命令

| 命令 | |
| :-- | :-- |
| `citedeck index` | 读取幻灯片文件夹里的所有 PDF，建立索引 |
| `citedeck serve [--host H] [--port P] [--share]` | 启动网页界面 |
| `citedeck eval [-k 1 3 5 10]` | 在标注好的问题集上给检索打分 |
| `citedeck viz` | 画出幻灯片向量的二维分布图 |

`make help` 可以看到这些命令和开发任务的快捷方式。

## 配置

设置环境变量，或者把 `.env.example` 复制成 `.env` 再改。

| 变量 | 默认值 | |
| :-- | :-- | :-- |
| `CITEDECK_SLIDES_DIR` | `data/slides` | PDF 所在文件夹 |
| `CITEDECK_INDEX_NAME` | `default_faiss` | 每套资料起一个名字，就能同时保留多个索引 |
| `CITEDECK_DOMAIN_NAME` | `the material in these slides` | 告诉模型这些幻灯片讲的是什么 |
| `CITEDECK_LLM_MODEL` | `deepseek-r1:8b` | Ollama 里的任意对话模型 |
| `CITEDECK_NUM_CTX` | `8192` | 向 Ollama 申请的上下文长度，内存不够就调小 |
| `CITEDECK_EMBED_MODEL` | `all-MiniLM-L6-v2` | 任意 sentence-transformers 模型，换了要重建索引 |
| `CITEDECK_TOP_K` | `8` | 每个问题给模型看几页 |
| `CITEDECK_QUIZ_ENABLED` | `true` | 关掉选择题，模型调用次数减半 |
| `CITEDECK_STRIP_HEADER_PATTERNS` | | 要忽略的页眉页脚文字，逗号分隔 |
| `CITEDECK_EVAL_QUESTIONS` | `data/benchmarks/sample_questions.json` | `citedeck eval` 用的问题集 |

`CITEDECK_ENV_FILE=path/to/file.env` 可以一次加载整套配置。如果 Ollama 跑在另一台机器上，设置它自己的
`OLLAMA_HOST` 变量即可。

默认的向量模型只懂英文。幻灯片是中文，或者想用中文问英文幻灯片，请换成多语言模型，例如
`paraphrase-multilingual-MiniLM-L12-v2`。

## 工作原理

```mermaid
flowchart LR
    A["PDF"] --> B["一页一个<br/>chunk"] --> D[("FAISS<br/>索引")]
    Q["问题"] --> G{"和幻灯片<br/>有关吗？"}
    G -- 无关 --> X["直接说明<br/>不调用模型"]
    G -- 有关 --> R["最相关的 8 页"]
    D -.-> R
    R --> L["Ollama 里的<br/>大模型"] --> C["核对引用"] --> U["回答、引用页<br/>和选择题"]
```

一页幻灯片本来就是一个完整的单元，所以 CiteDeck 从不拆分或合并，引用才能精确到页。
引用核对能确认模型确实看过那一页，至于那一页是否真的支持这句话，还要你自己判断，所以原页就放在旁边。
每一步的细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 检索评测

在 15 份机器学习幻灯片（共 835 页）上测试，每个主题一个问题。分数是“前 K 页里出现了正确那份幻灯片”
的问题占比：

| K | 1 | 3 | 5 | 10 |
| :-- | :--: | :--: | :--: | :--: |
| Recall@K | 0.933 (14/15) | 1.000 | 1.000 | 1.000 |

平均倒数排名（MRR）为 0.956。测试方法，以及怎么给自己的幻灯片打分，见
[docs/EVALUATION.md](docs/EVALUATION.md)。

这批幻灯片的向量投影到二维是这样的：

<img src="docs/assets/embedding_map.png" width="860" alt="835 页幻灯片向量的 PCA，以及每份幻灯片的平均位置">

## 路线图

- [ ] 混合检索（BM25 + 向量）和重排
- [ ] 更多后端：OpenAI 兼容接口、vLLM
- [ ] 更大的、标注到页的问题集

## 开发

```bash
pip install -e ".[dev]"
make lint test     # 不需要 Ollama，也不下载向量模型
```

参见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

[Apache-2.0](LICENSE) © [Wenbo (Alfred) Duan](https://github.com/olioDuan)。
