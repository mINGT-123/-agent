# 工业设备智能运维 Agent

基于 **RAG + Function Calling** 的工业设备智能运维助手，面向产线工程师日常使用场景。

## 功能

| 能力 | 描述 |
|------|------|
| 📖 设备手册检索 | 自然语言查询设备操作手册、技术参数 |
| 🔧 故障码诊断 | 输入故障码（C01-C05），返回原因+处理步骤+SOP |
| 📊 维修记录查询 | 查询历史维修台账，追溯设备故障历史 |
| 🧮 工程计算 | 温度换算、三相功率计算、单位换算 |
| 🛢️ 润滑周期查询 | 查询设备保养周期、油脂型号、润滑点 |

## 项目结构

```
Industrial-Maintenance-Agent/
├── app/
│   ├── agent.py        # Agent 核心：意图路由 + Tool Calling
│   ├── llm.py          # LLM 抽象层 (DeepSeek API / Qwen 本地)
│   ├── rag.py          # RAG 检索管线 (ChromaDB + BGE + BM25)
│   ├── tools.py        # 工具定义与执行 (故障码/计算/润滑)
│   └── config.py       # YAML 配置加载
├── knowledge/          # 知识库源文档
│   ├── manuals/        # 设备操作手册
│   ├── fault_codes/    # 故障码手册
│   └── maintenance_logs/  # 维修台账
├── scripts/
│   ├── build_kb.py     # 构建向量知识库
│   └── run.py          # 启动入口
├── ui/
│   └── app.py          # Gradio Web UI
├── config.yaml         # 配置文件
└── requirements.txt
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 LLM

编辑 `config.yaml`，选择 LLM 后端：

```yaml
llm:
  provider: "deepseek"  # 可选: deepseek | ollama | qwen_local

  deepseek:
    api_key: "${DEEPSEEK_API_KEY}"  # 或写 .env 文件: DEEPSEEK_API_KEY=your_api_key_here
```

### 3. 构建知识库

```bash
python scripts/build_kb.py
```

### 4. 启动

```bash
python scripts/run.py
```

浏览器打开 `http://localhost:7860`。

## 技术栈

- **Agent 框架**: 自研轻量 Agent 循环（意图路由 → RAG → Tool Calling → LLM 生成）
- **LLM**: DeepSeek API / Qwen 本地 / Ollama
- **RAG**: ChromaDB + BGE-small-zh-v1.5 + BM25 混合检索
- **UI**: Gradio
- **工具系统**: OpenAI Function Calling 格式，5 个工业场景工具

## Agent 工作流

```
用户提问
  ↓
意图路由 (Agent 判断需要 RAG / 工具 / 直接回答)
  ↓
┌────────────┬──────────────┬─────────────┐
│  RAG 检索  │  工具调用    │  直接回答    │
│ (ChromaDB) │ (Fault Code) │ (常识/闲聊) │
└─────┬──────┴──────┬───────┴──────┬──────┘
      └──────────────┴──────────────┘
                     ↓
            组装 Prompt (系统指令 + 检索结果 + 工具结果 + 对话历史)
                     ↓
              LLM 生成回复 (带来源引用)
```

## License

MIT
