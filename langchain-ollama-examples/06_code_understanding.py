"""
使用 langchain-ollama 做代码理解（Code Understanding）的示例。

本文件对应知乎文章《9个范例带你入门langchain》中的：
6）代码理解（Code Understanding）

核心思路：
- 把一个代码仓库中所有（或部分）源文件当成“文档”；
- 使用文本切分器对代码做合理切块（建议按函数/类边界或固定行数）；
- 使用本地 Ollama 的嵌入模型做向量化，存入向量库（这里用 FAISS）；
- 用 RetrievalQA 对代码提问，让模型在检索到的代码片段基础上作答。

依赖：
  pip install langchain langchain-ollama langchain-community faiss-cpu

注意：
- 示例中的 root_dir 需要改成你本地实际的代码目录。
"""

import os
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_classic.chains.retrieval_qa.base import RetrievalQA


def build_ollama_chat() -> ChatOllama:
    """构造 ChatOllama 实例，用于理解代码与回答问题。"""
    return ChatOllama(
        model="llama3.1",
        temperature=0,
        base_url="http://localhost:11434",
    )


def index_codebase(root_dir: Path):
    """
    为指定代码目录建立向量索引。

    步骤：
    1. 递归遍历 root_dir 下的源码文件（只示例处理 .py 文件，你可以按需扩展）。
    2. 使用 TextLoader 加载文件内容，并结合文件路径保存在 Document.metadata 里。
    3. 使用文本切分器（按字符数切分）把大文件拆分成多个小 Document。
    4. 用 OllamaEmbeddings 把每个 Document 向量化，并存入 FAISS。
    """
    llm_embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434",
    )

    docs = []

    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            # 这里只演示对 Python 源码做索引；你可以扩展为 .rs、.js 等
            if not filename.endswith(".py"):
                continue

            file_path = Path(dirpath) / filename
            try:
                loader = TextLoader(str(file_path), encoding="utf-8")
                # load 会读取文件内容为一个 Document 列表
                file_docs = loader.load()
            except Exception:
                # 某些文件可能因为编码问题读取失败，这里简单跳过
                continue

            # 给文档加上文件路径信息，方便之后在答案里引用
            for d in file_docs:
                d.metadata["source"] = str(file_path)
            docs.extend(file_docs)

    if not docs:
        raise RuntimeError(f"目录 {root_dir} 下没有找到可用于索引的 .py 文件")

    # 对 Document 再做一次统一切分（按字符数），避免单个文档太大
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        separators=["\n\n", "\n", " "],
    )
    split_docs = splitter.split_documents(docs)

    # 构建 FAISS 向量库
    vector_store = FAISS.from_documents(split_docs, llm_embeddings)
    n_files = len({d.metadata.get("source", "") for d in split_docs})
    print(f"已索引 {len(split_docs)} 个代码片段，来自 {n_files} 个文件。")
    return vector_store


def main():
    # 1. 设置你要索引的代码根目录（本脚本所在目录，即 langchain-ollama-examples）
    root_dir = Path(__file__).resolve().parent
    print(f"将为目录构建代码索引：{root_dir}")

    # 2. 构建向量索引
    vector_store = index_codebase(root_dir)

    # 3. 构建 RetrievalQA 链
    llm = build_ollama_chat()
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 10}),  # 检索前 10 个最相关片段，便于覆盖更多文件
        chain_type="stuff",
    )

    # 4. 示例问题：
    #    - 问某个函数是干什么用的；
    #    - 问项目里某个功能的大致实现思路。
    question = "这个代码仓库里，是否有与 `langchain` 或 `ollama` 相关的示例？它们大致在做什么？请用中文回答，并尽量给出文件路径。"
    print("=== 代码理解 / 问答示例 ===")
    print("问题：", question)

    result = qa_chain.invoke({"query": question})
    answer = result.get("result", result) if isinstance(result, dict) else result
    print("回答：", answer)


if __name__ == "__main__":
    main()

