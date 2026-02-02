"""
使用 langchain-ollama 构建一个简单的智能体（Agent）示例。

本文件对应知乎文章《9个范例带你入门langchain》中的：
9）智能体（Agents）

目标：
- 让 LLM（Ollama）根据自然语言任务自动决定是否调用某些工具；
- 工具示例：
    - RequestsGetTool：访问网页内容；
    - （可扩展）搜索、计算等。

注意：
- 为避免额外的账号与 API key 依赖，这里只使用 HTTP GET 工具，
  不接入 Google / Tavily 等外部搜索服务。

依赖：
  pip install langchain langchain-ollama langchain-community
"""

from langchain_ollama import ChatOllama
# LangChain 1.2+ 将 Agent 相关 API 迁移到 langchain_classic
from langchain_classic.agents import AgentType, initialize_agent
from langchain_community.tools import RequestsGetTool
from langchain_community.utilities.requests import GenericRequestsWrapper


def build_ollama_chat() -> ChatOllama:
    """
    构造 ChatOllama 实例。

    AgentType.ZERO_SHOT_REACT_DESCRIPTION 支持使用“工具描述”来决定调用哪个工具，
    ChatOllama 作为聊天模型可以很好地完成 ReAct 风格的推理。
    """
    return ChatOllama(
        model="llama3.1",
        temperature=0,
        base_url="http://localhost:11434",
    )


def build_tools():
    """
    构造智能体可用的工具列表。

    这里只示例一个 RequestsGetTool：
    - 输入：URL 字符串；
    - 输出：该 URL 的文本内容（通常是 HTML）。
    """
    # 新版 LangChain 出于安全原因，默认禁止“任意 HTTP 请求工具”。
    # 你必须显式 opt-in：allow_dangerous_requests=True
    # 风险提示：若把该 Agent 暴露给不可信用户，可能造成 SSRF 等安全问题。
    # 另外该工具需要提供 requests_wrapper（底层 requests 客户端封装）。
    http_get_tool = RequestsGetTool(
        requests_wrapper=GenericRequestsWrapper(),
        allow_dangerous_requests=True,
    )

    tools = [
        http_get_tool,
    ]
    return tools


def main():
    llm = build_ollama_chat()
    tools = build_tools()

    # 使用结构化的 ReAct Agent，更适合 Chat 模型（如 ChatOllama），输出更易解析
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,  # 打印推理过程和工具调用细节
        # 当模型输出不符合预期格式时，让 Agent 尝试自我纠错重试，而不是直接抛异常
        handle_parsing_errors=True,
    )

    # 示例 1：简单知识问答（可能不需要调用任何工具）
    question1 = "请简要介绍一下 Python 语言，控制在三句话以内。"
    print("=== 智能体示例 1：不一定需要工具 ===")
    print("问题：", question1)
    # AgentExecutor 推荐用 invoke 替代 run。输入键为 "input"，输出键通常为 "output"。
    result1 = agent.invoke({"input": question1})
    answer1 = result1.get("output", result1) if isinstance(result1, dict) else result1
    print("回答：", answer1)

    # 示例 2：需要访问网页的任务
    # 提醒：由于网页内容可能较长，LLM 可能只会简要概括。
    question2 = "请访问 https://news.ycombinator.com/ ，大致说说这个网站主要是干什么的？"
    print("\n=== 智能体示例 2：使用 HTTP 工具 ===")
    print("问题：", question2)
    result2 = agent.invoke({"input": question2})
    answer2 = result2.get("output", result2) if isinstance(result2, dict) else result2
    print("回答：", answer2)


if __name__ == "__main__":
    main()

