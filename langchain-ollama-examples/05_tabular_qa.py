"""
使用 langchain-ollama 做数据库问答（Querying Tabular Data）的示例。

本文件对应知乎文章《9个范例带你入门langchain》中的：
5）数据库问答（Querying Tabular Data）

目标：
- 演示如何让 Ollama + LangChain 通过自然语言查询 SQLite 数据库。
- 使用 Python 内置 sqlite3，无需单独安装 SQLite；若示例库不存在会自动创建并写入示例数据。

依赖：
  pip install langchain langchain-ollama langchain-community langchain-classic sqlalchemy
"""

import re
import sqlite3
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_classic.chains.sql_database.query import create_sql_query_chain

# 示例数据库路径：放在本脚本所在目录下的 data/ 中，便于直接运行
SCRIPT_DIR = Path(__file__).resolve().parent
DB_PATH = SCRIPT_DIR / "data" / "trees.db"


def ensure_sqlite_database(db_path: Path) -> None:
    """
    若数据库不存在则创建示例 SQLite 库并写入数据。
    使用 Python 内置 sqlite3，无需额外安装。
    表结构：SFTrees(qSpecies)，用于“旧金山树木种类”示例问答。
    """
    if db_path.exists():
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE SFTrees ("
            "id INTEGER PRIMARY KEY, "
            "qSpecies TEXT NOT NULL, "
            "qAddress TEXT)"
        )
        conn.executemany(
            "INSERT INTO SFTrees (qSpecies, qAddress) VALUES (?, ?)",
            [
                ("红枫", "123 Main St"),
                ("橡树", "456 Oak Ave"),
                ("红枫", "789 Park Rd"),
                ("梧桐", "100 Tree Ln"),
                ("橡树", "200 Forest Dr"),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    print(f"已创建示例数据库并写入数据：{db_path}")


def extract_sql_from_model_output(text: str) -> str:
    """
    从模型输出中提取纯 SQL。模型有时会返回「Here is the solution: ... SQLQuery: SELECT ...」，
    需要只保留 SQL 语句再交给 db.run() 执行。
    """
    text = text.strip()
    # 常见模式：SQLQuery: 后面跟 SQL，或直接以 SELECT/INSERT 等开头
    for pattern in (
        r"SQLQuery:\s*(.+?)(?:\n|$)",
        r"```sql\s*(.+?)```",
        r"```\s*(.+?)```",
        r"(SELECT\s+.+)",
        r"(INSERT\s+.+)",
    ):
        m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if m:
            return m.group(1).strip()
    return text


def build_ollama_chat() -> ChatOllama:
    """构造 ChatOllama 实例。"""
    return ChatOllama(
        model="llama3.1",
        temperature=0,
        base_url="http://localhost:11434",
    )


def main():
    # 1. 确保 SQLite 数据库存在（不存在则自动创建并写入示例数据）
    ensure_sqlite_database(DB_PATH)

    # 2. 构造 SQLDatabase 对象
    db_uri = f"sqlite:///{DB_PATH.absolute()}"
    db = SQLDatabase.from_uri(db_uri)

    # 3. 构造 LLM 与「自然语言 -> SQL」链（新版推荐，替代已移除的 SQLDatabaseChain）
    llm = build_ollama_chat()
    sql_chain = create_sql_query_chain(llm, db, k=5)

    # 4. 用自然语言提问：先生成 SQL，再执行，最后用结果拼成答案
    question = "旧金山这张树木表里，一共有多少种不同的树种？请用中文回答。"
    print("=== 数据库问答示例 ===")
    print("问题：", question)

    # 4.1 由 LLM 根据问题和 DB 结构生成 SQL
    raw_sql = sql_chain.invoke({"question": question})
    sql = extract_sql_from_model_output(raw_sql)
    print("生成 SQL：", sql)

    # 4.2 执行 SQL 获取结果
    try:
        result = db.run(sql, fetch="all")
    except Exception as e:
        result = f"执行出错: {e}"
    print("查询结果：", result)

    # 4.3 可选：用 LLM 把结果整理成自然语言（此处直接使用结果作为答案）
    answer = result if isinstance(result, str) else str(result)
    print("回答：", answer)


if __name__ == "__main__":
    main()

