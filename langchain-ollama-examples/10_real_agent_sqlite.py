"""
一个“真实可用”的 Agent 示例：让本地 Ollama + LangChain Agent 通过工具查询 SQLite 数据库回答问题。

你将学到：
- 如何用 langchain-ollama (ChatOllama) 作为 LLM
- 如何用 langchain_classic 的 initialize_agent 构建可用 Agent（兼容 LangChain 1.2+ 拆包）
- 如何用 @tool 暴露“安全的数据库查询工具”，让 Agent 真的能做事

运行前置：
1) 启动 Ollama 服务（另开终端保持运行）：
   ollama serve

2) 拉取需要的模型（示例使用 llama3.1，你也可以换成 qwen2 等）：
   ollama pull llama3.1

3) 安装依赖（建议虚拟环境）：
   pip install langchain langchain-ollama langchain-community langchain-classic sqlalchemy

运行方式：
- 直接运行（进入交互式 REPL）：
  python 10_real_agent_sqlite.py

- 或者带一个问题参数（非交互）：
  python 10_real_agent_sqlite.py "旧金山共有多少种不同树种？"

安全说明：
- 这个示例把“数据库查询”暴露为工具给模型使用。
- 为了降低风险，SQL 工具只允许 SELECT，并且只允许访问 SFTrees 表，且限制返回行数。
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.tools import tool


# 数据库文件放在本脚本所在目录下：langchain-ollama-examples/data/trees.db
SCRIPT_DIR = Path(__file__).resolve().parent
DB_PATH = SCRIPT_DIR / "data" / "trees.db"


def ensure_demo_db(db_path: Path) -> None:
    """如果示例数据库不存在，则创建并写入一批演示数据。"""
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
    """连接到示例 SQLite 数据库。"""
    ensure_demo_db(DB_PATH)
    return sqlite3.connect(str(DB_PATH))


@tool
def count_distinct_species() -> str:
    """
    统计示例库中不同树种（qSpecies）的数量。

    返回：
    - 一个 JSON 字符串，例如：count=3
    """
    conn = _connect()
    try:
        cur = conn.execute("SELECT COUNT(DISTINCT qSpecies) FROM SFTrees")
        (cnt,) = cur.fetchone()
        return json.dumps({"count": int(cnt)}, ensure_ascii=False)
    finally:
        conn.close()


@tool
def list_species(limit: int = 50) -> str:
    """
    列出示例库中出现过的所有树种（去重）。

    参数：
    - limit: 最多返回多少条（防止输出过长）

    返回：
    - JSON 字符串，例如：species=["红枫","橡树","梧桐"]
    """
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
    执行“受限的 SELECT SQL”并返回结果（供 Agent 使用）。

    安全限制：
    - 只允许 SELECT
    - 只允许访问 SFTrees 表（防止越权）
    - 强制 LIMIT（防止一次返回过多）

    参数：
    - sql: 需要执行的 SQL（建议只写 SELECT ... FROM SFTrees ...）
    - max_rows: 最多返回多少行

    返回：
    - JSON 字符串，例如：columns=["qSpecies"], rows=[["红枫"],["橡树"]]
    """
    if not isinstance(sql, str):
        raise ValueError("sql 必须是字符串")

    sql_clean = sql.strip().rstrip(";")
    if not re.match(r"(?is)^\\s*select\\b", sql_clean):
        raise ValueError("只允许 SELECT 查询")
    if re.search(r"(?is)\\bfrom\\b\\s+SFTrees\\b", sql_clean) is None:
        raise ValueError("只允许查询 SFTrees 表")

    max_rows = max(1, min(int(max_rows), 200))

    # 如果用户没写 LIMIT，我们自动加一个；如果写了 LIMIT，我们也不信任，强制外层再套一层限制。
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
    """构造本地 Ollama 聊天模型。"""
    return ChatOllama(
        model="llama3.1",
        temperature=0,
        base_url="http://localhost:11434",
    )


TOOLS = {
    "count_distinct_species": count_distinct_species,
    "list_species": list_species,
    "safe_select_sql": safe_select_sql,
}


SYSTEM_INSTRUCTIONS = f"""
你是一个可以通过“工具”访问本地 SQLite 数据库的智能体（Agent）。

你可以使用的工具如下（只允许从下列名称中选择）：
- count_distinct_species(): 统计不同树种数量，返回 JSON 字符串
- list_species(limit:int=50): 列出树种列表，返回 JSON 字符串
- safe_select_sql(sql:str, max_rows:int=20): 执行受限 SELECT，返回 JSON 字符串

你的输出必须是严格 JSON（不要 Markdown，不要解释，不要多余文字），表示下一步动作：

1) 调用工具：
{{"type":"tool","name":"工具名","args":{{...}}}}

2) 给出最终答案：
{{"type":"final","answer":"...中文回答..."}}

规则：
- 你可以多步调用工具（最多 6 步），每次会收到工具的返回结果（TOOL_RESULT）。
- 如果问题只需要计数/列举，请优先用 count_distinct_species / list_species。
- 如需复杂统计，再用 safe_select_sql。
- 最终 answer 必须是中文，且直接回答用户问题。
""".strip()


def _extract_first_json_object(text: str) -> str:
    """
    从模型输出中提取第一个 JSON 对象字符串。
    兼容模型偶尔在前后夹杂少量文字的情况。
    """
    text = text.strip()
    # 直接就是 JSON
    if text.startswith("{") and text.endswith("}"):
        return text
    # 尝试截取第一个 {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def run_agent(question: str) -> str:
    """
    一个可跑通、可控的“最小 Agent 循环”：
    - LLM 选择工具/给最终答案（严格 JSON）
    - Python 执行工具并把结果回灌给 LLM
    """
    llm = build_llm()

    messages: list[tuple[str, str]] = [
        ("system", SYSTEM_INSTRUCTIONS),
        ("user", question),
    ]

    for step in range(1, 7):
        resp = llm.invoke(messages)
        raw = resp.content if hasattr(resp, "content") else str(resp)
        payload_text = _extract_first_json_object(raw)

        try:
            payload = json.loads(payload_text)
        except Exception as e:
            # 告诉模型：格式不对，必须输出 JSON
            messages.append(
                (
                    "user",
                    f"FORMAT_ERROR: 你上一步没有输出合法 JSON。错误={e}. 你必须只输出 JSON 对象。",
                )
            )
            continue

        if payload.get("type") == "final":
            return str(payload.get("answer", "")).strip()

        if payload.get("type") != "tool":
            messages.append(
                ("user", "FORMAT_ERROR: JSON 中 type 必须是 tool 或 final。请重试。")
            )
            continue

        tool_name = payload.get("name")
        args = payload.get("args") or {}
        if tool_name not in TOOLS:
            messages.append(
                (
                    "user",
                    f"TOOL_ERROR: 未知工具 {tool_name!r}。只允许：{sorted(TOOLS.keys())}",
                )
            )
            continue

        try:
            tool_fn = TOOLS[tool_name]
            tool_result = tool_fn.invoke(args)  # @tool 生成的 Tool 支持 invoke(dict)
        except Exception as e:
            tool_result = f"TOOL_EXEC_ERROR: {e}"

        messages.append(
            ("user", f"TOOL_RESULT step={step} name={tool_name} result={tool_result}")
        )

    return "抱歉，我尝试了多步工具调用仍未得到稳定结果。请换一种问法或减少任务复杂度。"


def main():
    # 传参模式：python 10_real_agent_sqlite.py "你的问题"
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:]).strip()
        print(run_agent(question))
        return

    # 交互模式
    print("=== SQLite Agent 已启动 ===")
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
            a = run_agent(q)
            print("AI：", a)
        except Exception as e:
            print("运行出错：", e)


if __name__ == "__main__":
    main()

