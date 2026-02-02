"""
使用 langchain-ollama 做 API 交互（Interacting with APIs）的示例。

本文件对应知乎文章《9个范例带你入门langchain》中的：
7）API 交互（Interacting with APIs）

目标：
- 让 LLM（Ollama 本地模型）阅读一段简化的 API 文档说明；
- 利用 LangChain 的 APIChain，根据自然语言问题自动构造 HTTP 请求并调用真实 API；
- 把 API 返回的真实数据整理成自然语言回答。

这里示例使用开放的 restcountries API：
  BASE URL: https://restcountries.com/

依赖：
  pip install langchain langchain-ollama langchain-community
"""

from langchain_ollama import ChatOllama
from langchain_classic.chains.api.base import APIChain
from langchain_core.prompts import PromptTemplate


def build_ollama_chat() -> ChatOllama:
    """
    构造 ChatOllama 实例。

    APIChain 其实只需要一个“能根据提示生成文本”的 LLM，
    ChatOllama 作为聊天模型同样可以胜任。
    """
    return ChatOllama(
        model="llama3.1",
        temperature=0,
        base_url="http://localhost:11434",
    )


def main():
    # 1. 手工撰写简化版 API 文档（给 LLM 看的“说明书”）
    api_docs = """
BASE URL: https://restcountries.com/

API 说明：

1. 通过国家名称查询国家信息：
   - 请求路径: /v3.1/name/{name}
   - 路径参数:
       - name: 国家名称，例如 france, italy, china。
   - 返回: JSON 数组，每个元素包含该国家的详细信息。

2. 通过货币代码查询相关国家：
   - 请求路径: /v3.1/currency/{currency}
   - 路径参数:
       - currency: 3 位货币代码，例如 USD, CNY, EUR, COP。
   - 返回: 使用该货币的国家列表。

注意：
- 只允许调用以上两个端点。
- 对用户问题进行分析后，选择合适的端点和参数发起请求。
- 最终回答请使用中文。
"""

    # 2. 构造 LLM + APIChain
    llm = build_ollama_chat()
    # 新版模型有时会在“API url:”后输出解释文字，导致 requests 把整段文字当 URL 执行而报错。
    # 因此这里用更严格的 api_url_prompt，强制只输出一个可直接请求的 URL（不允许任何其它字符/解释）。
    strict_api_url_prompt = PromptTemplate(
        input_variables=["api_docs", "question"],
        template=(
            "你是一个只负责生成 URL 的助手。\n"
            "根据下面的 API 文档，为了回答用户问题，请生成需要调用的完整 API URL。\n"
            "严格要求：\n"
            "1) 只输出一个 URL（必须以 https:// 开头），不得包含任何解释、空格或其它文字；\n"
            "2) 输出中不得包含换行；\n"
            "3) 若无法确定，仍需输出你认为最合理的一个 URL。\n\n"
            "API Documentation:\n{api_docs}\n\n"
            "Question: {question}\n"
            "API url:"
        ),
    )
    chain = APIChain.from_llm_and_api_docs(
        llm=llm,
        api_docs=api_docs,
        api_url_prompt=strict_api_url_prompt,
        # 新版出于安全原因要求显式限制可访问域名，否则会报校验错误
        # 注意：该安全校验会同时比较「scheme + domain」，
        # 因此这里需要写成带 scheme 的完整域名（https://restcountries.com）
        limit_to_domains=["https://restcountries.com"],
        verbose=True,  # 打印推理和请求过程，方便调试
    )

    # 3. 示例 1：查询国家信息
    question1 = "能告诉我一些关于法国的基本信息吗？例如它在哪个洲、首都是哪里。"
    print("=== API 交互示例 1：按国家名称查询 ===")
    print("问题：", question1)
    result1 = chain.invoke({"question": question1})
    answer1 = result1.get("output", result1) if isinstance(result1, dict) else result1
    print("回答：", answer1)

    # 4. 示例 2：查询某货币对应的国家
    question2 = "使用货币 COP 的国家有哪些？"
    print("\n=== API 交互示例 2：按货币代码查询 ===")
    print("问题：", question2)
    result2 = chain.invoke({"question": question2})
    answer2 = result2.get("output", result2) if isinstance(result2, dict) else result2
    print("回答：", answer2)


if __name__ == "__main__":
    main()

