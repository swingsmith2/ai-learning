"""
使用 langchain-ollama 做结果评估（Evaluation）的示例。

本文件对应知乎文章《9个范例带你入门langchain》中的：
4）结果评估（Evaluation）

目标：
- 构建一个基于文档的问答链（RetrievalQA），使用 Ollama 作为 LLM。
- 准备一组「问题 + 标准答案」。
- 让问答链生成预测答案，再用 QAEvalChain（同样基于 Ollama）对预测结果打分。

依赖：
  pip install langchain langchain-ollama langchain-community faiss-cpu
"""

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_classic.evaluation.qa import QAEvalChain


def build_ollama_chat() -> ChatOllama:
    """构造 ChatOllama 实例。"""
    return ChatOllama(
        model="llama3.1",
        temperature=0,
        base_url="http://localhost:11434",
    )


def build_corpus() -> list[Document]:
    """
    构造一个简单的“语料库”（模拟爱丽丝梦游仙境片段），用于问答与评估。

    实际项目中，你会从文件系统 / 数据库 / 爬虫等加载真实文档。
    """
    text = """
    Alice was beginning to get very tired of sitting by her sister on the bank,
    and of having nothing to do: once or twice she had peeped into the book her sister was reading,
    but it had no pictures or conversations in it.

    A White Rabbit with pink eyes ran close by her and took a watch out of its waistcoat-pocket.
    Alice had never before seen a rabbit with a waistcoat-pocket, or a watch to take out of it.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", " "],
    )
    return splitter.create_documents([text])


def main():
    # 1. 初始化 LLM 与 Embeddings
    llm = build_ollama_chat()
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434",
    )

    # 2. 准备文档并构建向量检索
    docs = build_corpus()
    vector_store = FAISS.from_documents(docs, embeddings)

    # 3. 基于检索构建问答链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        chain_type="stuff",
        input_key="question",  # 指定输入字典中问题字段的 key
    )

    # 4. 构造测试集：问题 + 人工“标准答案”
    #    注意：这里标准答案只是演示，真实评估时应由人严格标注。
    question_answers = [
        {
            "question": "是谁拿出了怀表并从马甲口袋里看时间？",
            "answer": "白兔",
        },
        {
            "question": "爱丽丝一开始是和谁一起坐在河岸边？",
            "answer": "她的姐姐",
        },
    ]

    # 5. 让 QA 链对每个问题生成预测结果（用 batch 替代已弃用的 apply）
    predictions = qa_chain.batch([{"question": qa["question"]} for qa in question_answers])

    print("=== 模型预测结果 ===")
    for qa, pred in zip(question_answers, predictions, strict=False):
        print(f"问题: {qa['question']}")
        print(f"标准答案: {qa['answer']}")
        print(f"模型回答: {pred['result']}")
        print("-" * 40)

    # 6. 使用 QAEvalChain（基于同一个或另一个 LLM）来打分
    eval_chain = QAEvalChain.from_llm(llm)

    graded_outputs = eval_chain.evaluate(
        question_answers,
        predictions,
        question_key="question",
        prediction_key="result",
        answer_key="answer",
    )

    print("\n=== 评估结果（LLM 打分） ===")
    for qa, pred, grade in zip(question_answers, predictions, graded_outputs, strict=False):
        print(f"问题: {qa['question']}")
        print(f"标准答案: {qa['answer']}")
        print(f"模型回答: {pred['result']}")
        # QAEvalChain 返回的 dict 键为 "results"（非 "text"）
        grade_text = grade.get("results", grade.get("text", str(grade)))
        print(f"评分: {grade_text.strip() if isinstance(grade_text, str) else grade_text}")
        print("=" * 40)


if __name__ == "__main__":
    main()

