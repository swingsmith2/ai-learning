"""
使用 langchain-ollama 做文档问答的示例。

本文件对应知乎文章《9个范例带你入门langchain》中的：
2）文档问答（短文本问答 / 长文本问答）

说明：
- 短文本问答：直接把“上下文 + 问题”送进模型。
- 长文本问答：构建 RAG（检索增强生成）：
    文本切块 -> 文本向量化 -> 向量检索 -> 把检索结果 + 问题交给模型。

依赖：
  pip install langchain langchain-ollama langchain-community faiss-cpu
"""

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.retrieval_qa.base import RetrievalQA


def build_ollama_llm() -> ChatOllama:
    """构造 ChatOllama 实例。"""
    return ChatOllama(
        model="llama3.1",
        temperature=0.1,
        base_url="http://localhost:11434",
    )


def qa_short_text():
    """
    短文本问答示例。

    思路：
    - 人为写一段很短的“知识库”上下文；
    - 问一个简单的问题，让模型在上下文里找答案。
    """
    llm = build_ollama_llm()

    context = """
    Rachel is 30 years old.
    Bob is 45 years old.
    Kevin is 65 years old.
    """
    question = "谁的年龄小于 40 岁？请用中文回答。"

    messages = [
        (
            "system",
            "你是一个阅读理解助手，只能根据给定的上下文回答问题。",
        ),
        (
            "user",
            f"以下是已知信息：\n{context}\n\n问题：{question}",
        ),
    ]

    resp = llm.invoke(messages)
    print("=== 短文本问答示例 ===")
    print(resp.content)


def qa_long_text_with_retrieval():
    """
    长文本问答示例（RAG）。

    思路：
    1）准备一段较长文本（可以想象是一本书的一部分）。
    2）使用文本切分器按 chunk 切分。
    3）用 OllamaEmbeddings 把每个 chunk 转成向量，存入 FAISS。
    4）通过向量检索找出和用户问题最相关的若干 chunk。
    5）把这些 chunk 作为上下文交给 LLM 回答问题。
    """
    llm = build_ollama_llm()

    long_text = """
    Alice was beginning to get very tired of sitting by her sister on the bank,
    and of having nothing to do: once or twice she had peeped into the book her sister was reading,
    but it had no pictures or conversations in it, 'and what is the use of a book,' thought Alice
    'without pictures or conversations?'

    So she was considering in her own mind (as well as she could, for the hot day made her feel
    very sleepy and stupid), whether the pleasure of making a daisy-chain would be worth the trouble
    of getting up and picking the daisies, when suddenly a White Rabbit with pink eyes ran close by her.

    There was nothing so very remarkable in that; nor did Alice think it so very much out of the way
    to hear the Rabbit say to itself, 'Oh dear! Oh dear! I shall be late!' (when she thought it over afterwards,
    it occurred to her that she ought to have wondered at this, but at the time it all seemed quite natural);
    but when the Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then hurried on,
    Alice started to her feet, for it flashed across her mind that she had never before seen a rabbit
    with either a waistcoat-pocket, or a watch to take out of it, and burning with curiosity, she ran across the field
    after it, and was just in time to see it pop down a large rabbit-hole under the hedge.
    """ * 5  # 重复多次，模拟“较长文档”

    # 1. 切分为多个 Document
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", " "],
    )
    docs = splitter.create_documents([long_text])

    # 2. 构造 embeddings（使用 OllamaEmbeddings，本地模型向量化）
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",  # 常见的开源嵌入模型名称，根据你本地情况调整
        base_url="http://localhost:11434",
    )

    # 3. 文档向量化 + 建立 FAISS 索引
    vector_store = FAISS.from_documents(docs, embeddings)

    # 4. 构造 RetrievalQA 链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(
            search_kwargs={"k": 4}  # 每次检索最相关的 4 段
        ),
        chain_type="stuff",  # 简单策略：把检索到的上下文直接拼接
    )

    question = "爱丽丝最开始在跟谁一起坐在河岸边？请用中文简要回答。"
    print("=== 长文本问答示例（RAG） ===")
    print("问题：", question)
    # 使用 invoke 替代已弃用的 run；RetrievalQA 的输入键为 "query"，返回 dict 含 "result"
    result = qa_chain.invoke({"query": question})
    answer = result.get("result", result) if isinstance(result, dict) else result
    print("回答：", answer)


if __name__ == "__main__":
    qa_short_text()
    print("\n" + "=" * 80 + "\n")
    qa_long_text_with_retrieval()

