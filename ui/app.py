"""
Gradio Web UI for Industrial Maintenance Agent.
"""

import sys
sys.path.insert(0, ".")

import gradio as gr

from app.agent import MaintenanceAgent

# Global agent instance (lazy init)
_agent: MaintenanceAgent | None = None
_current_provider: str = "deepseek"


def get_agent(provider: str = None) -> MaintenanceAgent:
    global _agent, _current_provider
    if provider is None:
        provider = _current_provider
    if _agent is None or _current_provider != provider:
        if _agent is None:
            _agent = MaintenanceAgent(provider=provider)
        else:
            _agent.switch_provider(provider)
        _current_provider = provider
    return _agent


def chat(message: str, history: list[dict], provider: str):
    agent = get_agent(provider)

    try:
        response = agent.chat(message)
    except Exception as e:
        history.append({"role": "assistant", "content": f"错误: {e}"})
        yield history
        return

    # Build sources footer
    model_label = "DeepSeek" if provider == "deepseek" else "Ollama (qwen2.5:3b)"
    footer = f"\n\n🤖 模型: {model_label}"
    if response.sources:
        footer += "\n📚 参考文档: " + ", ".join(response.sources[:5])
    if response.tool_calls:
        tools_used = [tc["name"] for tc in response.tool_calls]
        footer += "\n🔧 调用工具: " + ", ".join(tools_used)

    history.append({"role": "assistant", "content": response.answer + footer})
    yield history


def clear_history():
    global _agent
    _agent.clear_history()
    return []


def on_model_change(provider: str):
    global _agent, _current_provider
    if _agent is not None:
        _agent.switch_provider(provider)
    _current_provider = provider
    return []


CSS = """
.agent-header { text-align: center; margin-bottom: 20px; }
.agent-header h1 { font-size: 1.6em; color: #1a56db; }
.agent-header p { color: #6b7280; font-size: 0.95em; }
footer { visibility: hidden; }
.chatbot-main .bubble,
.chatbot-main .message {
    margin-bottom: 28px !important;
    border-bottom: 1px solid #e5e7eb !important;
    padding-bottom: 20px !important;
}
.chatbot-main .bubble:last-child,
.chatbot-main .message:last-child {
    margin-bottom: 0 !important;
    border-bottom: none !important;
    padding-bottom: 0 !important;
}
"""


def create_ui() -> gr.Blocks:
    with gr.Blocks(title="工业设备智能运维助手") as demo:
        gr.HTML(
            """
            <div class="agent-header">
                <h1>🏭 工业设备智能运维助手</h1>
                <p>基于 RAG + Function Calling 的产线设备智能运维 Agent</p>
            </div>
            """
        )

        model_selector = gr.Dropdown(
            choices=[
                ("DeepSeek API (deepseek-chat)", "deepseek"),
                ("Ollama 本地 (qwen2.5:3b)", "ollama"),
            ],
            value="deepseek",
            label="模型选择",
            interactive=True,
        )

        chatbot = gr.Chatbot(
            height=480,
            placeholder="输入你的问题，如：3号线挤压机最近一次故障是什么原因？",
            elem_classes="chatbot-main",
        )

        with gr.Row():
            msg = gr.Textbox(
                scale=9,
                placeholder="输入设备问题、故障码或工程计算...",
                show_label=False,
                container=False,
            )
            submit_btn = gr.Button("发送", scale=1, variant="primary")

        with gr.Row():
            clear_btn = gr.Button("清空对话", size="sm")
            gr.Examples(
                examples=[
                    "3号线挤压机最近一次故障是什么原因？",
                    "C02故障码是什么意思？怎么处理？",
                    "轴承温度182°C等于多少华氏度？",
                    "挤压机的润滑周期是多久？用什么油脂？",
                    "380V电压、50A电流，功率是多少？",
                    "C01故障码怎么排查？",
                    "上次3号线挤压机维修用了什么备件？",
                ],
                inputs=msg,
                label="试试这些问题",
            )

        msg.submit(chat, [msg, chatbot, model_selector], [chatbot]).then(
            lambda: "", None, [msg]
        )
        submit_btn.click(chat, [msg, chatbot, model_selector], [chatbot]).then(
            lambda: "", None, [msg]
        )
        clear_btn.click(clear_history, None, [chatbot])
        model_selector.change(on_model_change, [model_selector], [chatbot])

    return demo


def main():
    import os
    chroma_dir = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
    if not os.path.exists(chroma_dir) or not os.listdir(chroma_dir):
        print("=" * 50)
        print("  知识库尚未构建，正在自动构建...")
        print("=" * 50)
        from app.rag import RAGPipeline
        rag = RAGPipeline()
        rag.build()
        print("\n  知识库就绪，启动 UI...\n")

    demo = create_ui()
    demo.launch(
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=CSS,
    )


if __name__ == "__main__":
    main()
