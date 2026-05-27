"""
Industrial Maintenance Agent core.
Pipeline: intent routing → RAG retrieval → tool calling → LLM generation.
"""

import json
from dataclasses import dataclass, field
from typing import Any

from .config import load_config
from .llm import LLMProvider
from .rag import RAGPipeline
from .tools import TOOL_DEFINITIONS, execute_tool, get_tool_descriptions

SYSTEM_PROMPT = """你是一个工业设备智能运维助手，服务于产线工程师和维修技术人员。
你的知识范围包括：设备手册查阅、故障码诊断、维修记录检索、工程计算和保养周期查询。

规则：
1. 回答基于检索到的文档和工具返回的数据，**必须注明信息来源**（文档名或工具名）
2. 如果你无法从知识库或工具中找到答案，诚实告知，不要编造
3. 工程计算给出完整公式和中间步骤
4. 用中文回答，专业术语保留英文缩写（如 SOP、RPM 等）
5. 回答简洁有条理，工程师需要的是可操作的结论

{tool_descriptions}
"""


@dataclass
class AgentResponse:
    answer: str
    sources: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)


class MaintenanceAgent:
    def __init__(self, config=None, provider: str = None):
        if config is None:
            config = load_config()
        self.cfg = config
        self.provider = provider or config.llm.provider
        self.llm = LLMProvider(config, provider=self.provider)
        self.rag = RAGPipeline(config)
        self._history: list[dict[str, str]] = []
        self._max_history = config.agent.max_history_turns
        self._max_tool_calls = config.agent.max_tool_calls

    def switch_provider(self, provider: str):
        """Switch to a different LLM provider."""
        self.provider = provider
        self.llm = LLMProvider(self.cfg, provider=provider)
        self._history.clear()

    def chat(self, user_input: str) -> AgentResponse:
        sources: list[str] = []
        tool_calls: list[dict] = []

        # Step 1: RAG retrieval
        rag_context = ""
        if self.rag.is_ready():
            results = self.rag.search(user_input)
            if results:
                rag_parts = []
                for r in results:
                    rag_parts.append(
                        f"[来源: {r['source']}] {r['text']}"
                    )
                    sources.append(r["source"])
                rag_context = "\n\n---\n".join(rag_parts)

        # Step 2: Build messages
        system = SYSTEM_PROMPT.format(
            tool_descriptions=get_tool_descriptions()
        )
        messages = [{"role": "system", "content": system}]

        # Inject history
        start = max(0, len(self._history) - self._max_history * 2)
        messages.extend(self._history[start:])

        # Inject RAG context
        if rag_context:
            messages.append({
                "role": "system",
                "content": f"以下是从知识库检索到的相关文档，请在回答中引用：\n\n{rag_context}",
            })

        messages.append({"role": "user", "content": user_input})

        # Step 3: LLM call with tool support
        remaining_tools = self._max_tool_calls

        while True:
            response = self.llm.chat(messages, tools=TOOL_DEFINITIONS if remaining_tools > 0 else None)

            # Check if it's a tool_call response (JSON string for DeepSeek/Ollama)
            if remaining_tools > 0 and isinstance(response, str) and response.startswith("[{"):
                try:
                    parsed = json.loads(response)
                except json.JSONDecodeError:
                    final_answer = response
                    break

                for tc in parsed:
                    if remaining_tools <= 0:
                        break
                    tool_name = tc["name"]
                    tool_args = tc["arguments"]
                    tool_result = execute_tool(tool_name, tool_args)

                    tool_calls.append({
                        "name": tool_name,
                        "arguments": tool_args,
                        "result": tool_result,
                    })

                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": f"call_{len(tool_calls)}",
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(tool_args, ensure_ascii=False),
                            },
                        }],
                    })
                    messages.append({
                        "role": "tool",
                        "content": tool_result,
                        "tool_call_id": f"call_{len(tool_calls)}",
                    })
                    remaining_tools -= 1

                # Continue loop for LLM to process tool results
                continue
            else:
                final_answer = response
                break

        # Step 4: Update history
        self._history.append({"role": "user", "content": user_input})
        self._history.append({"role": "assistant", "content": final_answer})

        return AgentResponse(
            answer=final_answer,
            sources=list(set(sources)),
            tool_calls=tool_calls,
        )

    def clear_history(self):
        self._history.clear()
