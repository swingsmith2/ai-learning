"""
LangGraph 示例：用“图”方式构建一个可用的 SQLite Agent（本地 Ollama 驱动）。

这个示例解决的问题：
- LangChain 旧版 AgentExecutor/initialize_agent 会提示“推荐迁移到 LangGraph”
- LangGraph 提供更稳定的 tool-calling/状态编排能力

功能：
- 自动创建一个示例 SQLite 库：langchain-ollama-examples/data/trees.db
- 提供 3 个工具给 Agent 调用：
  - count_distinct_species(): 统计不同树种数量
  - list_species(limit=50): 列出树种
  - safe_select_sql(sql, max_rows=20): 执行受限 SELECT（只允许 SFTrees 表）
- 用 LangGraph 的 prebuilt ReAct agent 进行工具调用与多步推理

运行前置：
1) 启动 Ollama（另开终端保持运行）：
   ollama serve

2) 拉取模型（示例用 llama3.1，可替换为你本地已有的）：
   ollama pull llama3.1

3) 安装依赖（在你的 .venv 中）：
   pip install -U langgraph
   pip install langchain langchain-ollama langchain-community sqlalchemy

运行：
- 单次提问：
  python 11_langgraph_agent_sqlite.py "旧金山共有多少种不同树种？"

- 交互模式：
  python 11_langgraph_agent_sqlite.py
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

# LangGraph（由 LangChain 提供的新入口，避免 LangGraph v1 的弃用警告）
from langchain.agents import create_agent


SCRIPT_DIR = Path(__file__).resolve().parent
DB_PATH = SCRIPT_DIR / "data" / "trees.db"


def ensure_demo_db(db_path: Path) -> None:
    """若示例库不存在则创建并写入演示数据。"""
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


def _connect() -> sqlite3.Connection:
    ensure_demo_db(DB_PATH)
    return sqlite3.connect(str(DB_PATH))


@tool
def count_distinct_species() -> str:
    """统计不同树种数量。返回 JSON 字符串：count=3 这种结构。"""
    conn = _connect()
    try:
        cur = conn.execute("SELECT COUNT(DISTINCT qSpecies) FROM SFTrees")
        (cnt,) = cur.fetchone()
        return json.dumps({"count": int(cnt)}, ensure_ascii=False)
    finally:
        conn.close()


@tool
def list_species(limit: int = 50) -> str:
    """列出树种列表（去重）。返回 JSON 字符串：species=[...]。"""
    limit = max(1, min(int(limit), 200))
    conn = _connect()
    try:
        cur = conn.execute(
            "SELECT DISTINCT qSpecies FROM SFTrees ORDER BY qSpecies LIMIT ?",
            (limit,),
        )
        rows = [r[0] for r in cur.fetchall()]
        return json.dumps({"species": rows}, ensure_ascii=False)
    finally:
        conn.close()


@tool
def safe_select_sql(sql: str, max_rows: int = 20) -> str:
    """
    执行受限 SELECT 并返回结果（JSON）。

    限制：
    - 只允许 SELECT
    - 只允许查询 SFTrees 表
    - 强制 LIMIT max_rows
    """
    if not isinstance(sql, str):
        raise ValueError("sql 必须是字符串")

    sql_clean = sql.strip().rstrip(";")
    if not re.match(r"(?is)^\\s*select\\b", sql_clean):
        raise ValueError("只允许 SELECT 查询")
    if re.search(r"(?is)\\bfrom\\b\\s+SFTrees\\b", sql_clean) is None:
        raise ValueError("只允许查询 SFTrees 表")

    max_rows = max(1, min(int(max_rows), 200))
    wrapped_sql = f"SELECT * FROM ({sql_clean}) LIMIT {max_rows}"

    conn = _connect()
    try:
        cur = conn.execute(wrapped_sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        return json.dumps({"columns": cols, "rows": rows}, ensure_ascii=False)
    finally:
        conn.close()


def build_llm() -> ChatOllama:
    """本地 Ollama Chat 模型。"""
    return ChatOllama(
        model="llama3.1",
        temperature=0,
        base_url="http://localhost:11434",
    )


def build_graph_agent():
    """
    创建 LangGraph Agent（LangChain 的新入口 create_agent）。

    说明：
    - LangGraph v1 起：不再推荐从 langgraph.prebuilt 导入 create_react_agent
    - 使用 langchain.agents.create_agent 会返回一个“已编译的 StateGraph”，可直接 invoke
    """
    llm = build_llm()
    tools = [count_distinct_species, list_species, safe_select_sql]
    return create_agent(model=llm, tools=tools)


def ask_once(agent, question: str) -> str:
    """单次提问，返回最终回答文本。"""
    state = agent.invoke({"messages": [HumanMessage(content=question)]})
    return state["messages"][-1].content


def main():
    agent = build_graph_agent()

    # 参数模式：python 11_langgraph_agent_sqlite.py "你的问题"
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:]).strip()
        print(ask_once(agent, q))
        return

    # 交互模式
    print("=== LangGraph SQLite Agent 已启动 ===")
    print(f"示例库路径：{DB_PATH}")
    print("示例问题：")
    print("- 旧金山共有多少种不同树种？")
    print("- 列出所有树种")
    print("- 用 SQL 查一下：SELECT qSpecies, COUNT(*) c FROM SFTrees GROUP BY qSpecies ORDER BY c DESC")
    print("输入 exit 退出。\n")

    while True:
        try:
            q = input("你问：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            return
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("退出。")
            return
        try:
            a = ask_once(agent, q)
            print("AI：", a)
        except Exception as e:
            print("运行出错：", e)


if __name__ == "__main__":
    main()

