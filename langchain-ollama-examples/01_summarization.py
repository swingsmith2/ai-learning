"""
使用 langchain-ollama 做文本总结的示例。

本文件对应知乎文章《9个范例带你入门langchain》中的：
1）文本总结（短文本 / 长文本）

说明：
- 本示例使用本地 Ollama 服务作为大模型提供方，而不是 OpenAI。
- 需要先在本机安装并启动 Ollama（https://ollama.com），并拉取相应模型：
  例如：`ollama pull llama3.1` 或其他你喜欢的模型。
- 还需要安装 Python 依赖（建议在虚拟环境里执行）：
  pip install langchain langchain-ollama langchain-community faiss-cpu
"""

from langchain_ollama import ChatOllama  # langchain-ollama 的聊天模型封装
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


def build_ollama_llm() -> ChatOllama:
    """
    构造一个指向本地 Ollama 的 ChatOllama 实例。

    关键参数：
    - model: 使用的本地模型名称，需要事先通过 `ollama pull` 下载好。
    - temperature: 采样温度，越低越稳定，越高越有创造性。
    - base_url: Ollama 服务地址，默认 http://localhost:11434。
    """
    return ChatOllama(
        model="llama3.1",  # 根据你的实际模型名称修改
        temperature=0.1,
        base_url="http://localhost:11434",
    )


def summarize_short_text():
    """
    短文本总结示例。

    思路：
    - 直接把一小段文本丢给模型，并在系统提示中要求“用5岁小孩能懂的方式”总结。
    - 适合 token 很少、远小于模型上下文长度的场景。
    """
    llm = build_ollama_llm()

    confusing_text = """
    For the next 130 years, debate raged.
    Some scientists called Prototaxites a lichen, others a fungus, and still others clung to the notion that it was some kind of tree.
    “The problem is that when you look up close at the anatomy, it’s evocative of a lot of different things, but it’s diagnostic of nothing,” says Boyce.
    “And it’s so damn big that when whenever someone says it’s something, everyone else’s hackles get up: ‘How could you have a lichen 20 feet tall?’”
    """

    system_prompt = (
        "你是一个善于给儿童讲解复杂知识的老师。"
        "请用 5 岁小朋友也能听懂的方式，总结下面这段英文的主要意思，使用中文回答。"
    )

    # ChatOllama 采用对话形式，messages 是角色+内容的列表
    messages = [
        ("system", system_prompt),
        ("user", confusing_text),
    ]

    response = llm.invoke(messages)
    print("=== 短文本总结示例 ===")
    print(response.content)


def summarize_long_text():
    """
    长文本总结示例（对应原文中的 load_summarize_chain + map_reduce）。

    思路（手动实现 map_reduce，总结逻辑）：
    - 对长文本先切块（chunking），避免超过模型上下文限制。
    - 第一步：对每个 chunk 做“局部总结”（map 阶段）。
    - 第二步：把所有局部总结拼接起来，再让模型对这些总结做一次“总总结”（reduce 阶段）。
    """
    llm = build_ollama_llm()

    # 这里为了示例直接写一大段重复文本，实际使用时可以从文件中读取
    long_text = (
        "Alice was beginning to get very tired of sitting by her sister on the bank, "
        "and of having nothing to do: once or twice she had peeped into the book her sister was reading, "
        "but it had no pictures or conversations in it, 'and what is the use of a book,' thought Alice "
        "'without pictures or conversations?'\n"
    ) * 50  # 人为重复多次，形成“长文”

    # 1. 切分长文本为多个 Document
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # 每个 chunk 大小（字符数）
        chunk_overlap=50,    # 相邻 chunk 之间重叠字符数，帮助模型保持上下文连贯
        separators=["\n\n", "\n", " "],
    )
    docs = splitter.create_documents([long_text])

    # 2. 定义“局部总结”的 prompt：对每个文本块分别做简短总结
    map_prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "你是一个文本总结助手。\n"
            "请用中文简要总结下面这段文本的关键信息（控制在 2-3 句）：\n\n"
            "{text}"
        ),
    )
    map_chain = map_prompt | llm | StrOutputParser()

    # 对每个 chunk 批量生成局部总结
    chunk_summaries = map_chain.batch(
        [{"text": doc.page_content} for doc in docs],
        config={"max_concurrency": 4},  # 简单并发控制
    )

    # 3. 定义“总总结”的 prompt：对所有局部总结再做一次更高层的概括
    reduce_prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "下面是若干段对同一篇长文的局部总结，请把它们合并成一个整体的中文摘要，"
            "要求结构清晰、去除重复信息、控制在 5-8 句：\n\n"
            "{text}"
        ),
    )
    reduce_chain = reduce_prompt | llm | StrOutputParser()

    combined_summaries = "\n\n".join(chunk_summaries)
    final_summary = reduce_chain.invoke({"text": combined_summaries})

    print("=== 长文本总结示例（手动 map_reduce） ===")
    print(final_summary)


if __name__ == "__main__":
    # 依次演示短文本和长文本的总结
    summarize_short_text()
    print("\n" + "=" * 80 + "\n")
    summarize_long_text()

