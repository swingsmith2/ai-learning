"""
使用 langchain-ollama 实现一个“炒股助手”工作流示例。

工作流分 3 步：
1）基本面 / 证券数据分析（例如财报、估值、行业信息）；
2）技术分析（K 线 / 均线 / 成交量等的结论，作为文本输入即可）；
3）舆情分析（新闻 / 社交媒体摘要），最后综合给出建议。

为了示例简单、可跑通：
- 不直接接入真实行情 / 新闻 API，而是通过“粘贴数据文本”的方式，把结果交给 LLM 做分析；
- 使用本地 Ollama + llama3.1 模型，你可以按需修改模型名称。

依赖（与本目录其他示例一致）：
  pip install langchain langchain-ollama langchain-core langchain-community
"""

from typing import Dict

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def build_ollama_chat() -> ChatOllama:
    """构造一个指向本地 Ollama 的聊天模型。"""
    return ChatOllama(
        model="llama3.1",  # 按你的实际模型名称修改
        temperature=0.1,
        base_url="http://localhost:11434",
    )


def build_chains(llm: ChatOllama) -> Dict[str, StrOutputParser]:
    """构造 3 个子链：基本面分析 / 技术分析 / 舆情分析 + 1 个综合结论链。"""

    # 1. 基本面 / 证券数据分析
    fundamental_prompt = ChatPromptTemplate.from_template(
        """
你是一个资深证券分析师，擅长阅读财报和基本面数据。

股票代码：{symbol}
下面是该股票的“基本面 / 证券数据”摘要（可能来自财报、估值表、行业分析等）：
----------------
{fundamentals}
----------------

请你完成：
1）用要点列出该公司的业务结构、盈利能力、成长性和财务风险（用中文）；
2）给出你对当前估值水平的主观判断（低估 / 合理 / 偏高，并说明理由）；
3）用 0-10 分给出一个“基本面评分”，并用一句话总结理由。

回答格式：
[基本面要点]
...
[估值判断]
...
[基本面评分]
...
"""
    )
    fundamental_chain = fundamental_prompt | llm | StrOutputParser()

    # 2. 技术分析
    technical_prompt = ChatPromptTemplate.from_template(
        """
你是一个技术分析交易员。

股票代码：{symbol}
下面是“基本面分析结论”：
----------------
{fundamental_analysis}
----------------

下面是最近一段时间的价格 / 技术指标摘要（例如：近期趋势、支撑阻力位、MACD、RSI 等）：
----------------
{technical_raw}
----------------

请你完成：
1）判断当前处于什么阶段（上升 / 震荡 / 下跌等），并说明依据；
2）给出关键技术位（支撑 / 阻力）和可能的突破/回调情景；
3）用 0-10 分给出一个“技术面评分”，并用一句话总结短期风险和机会。

回答格式：
[技术分析]
...
[技术评分]
...
"""
    )
    technical_chain = technical_prompt | llm | StrOutputParser()

    # 3. 舆情分析
    sentiment_prompt = ChatPromptTemplate.from_template(
        """
你现在扮演一名舆情分析师。

股票代码：{symbol}
基本面结论：
----------------
{fundamental_analysis}
----------------

技术面结论：
----------------
{technical_analysis}
----------------

下面是近期相关舆情 / 新闻 / 社交媒体摘要（正负面混合）：
----------------
{sentiment_raw}
----------------

请你完成：
1）区分正面 / 负面 / 中性信息，各给出 2-3 条要点；
2）判断整体市场情绪（偏乐观 / 中性 / 偏悲观），并说明原因；
3）用 0-10 分给出一个“舆情情绪评分”（越高越乐观）。

回答格式：
[舆情要点]
...
[舆情评分]
...
"""
    )
    sentiment_chain = sentiment_prompt | llm | StrOutputParser()

    # 4. 综合交易建议
    final_prompt = ChatPromptTemplate.from_template(
        """
你是一个理性的投资顾问，需要综合基本面、技术面和舆情三个维度给出交易建议。

股票代码：{symbol}

[基本面分析]
{fundamental_analysis}

[技术面分析]
{technical_analysis}

[舆情分析]
{sentiment_analysis}

请你完成：
1）分别用 1-2 句话重新总结三个维度的核心结论；
2）给出一个综合评分（0-10 分），并说明各维度大致权重（例如：基本面 50%，技术面 30%，舆情 20%）；
3）给出一个操作建议（仅供学习参考）：例如“谨慎买入 / 观望 / 分批减仓 / 高风险投机”等；
4）列出 3-5 条需要特别关注的风险点（政策、业绩、估值、流动性等）。

请用结构化的小标题 + 列表方式输出，使用中文。
"""
    )
    final_chain = final_prompt | llm | StrOutputParser()

    return {
        "fundamental": fundamental_chain,
        "technical": technical_chain,
        "sentiment": sentiment_chain,
        "final": final_chain,
    }


def main():
    print("=== 炒股助手 · 工作流示例（基本面 -> 技术面 -> 舆情 -> 综合建议）===\n")
    symbol = input("请输入股票代码（例如 600000 或 AAPL）：").strip()
    if not symbol:
        print("股票代码不能为空。")
        return

    print(
        "\n第一步：请粘贴该股票的【基本面 / 证券数据】摘要（财报要点、估值、行业分析等），然后回车结束：\n"
    )
    fundamentals = []
    while True:
        line = input()
        if line.strip() == "":
            break
        fundamentals.append(line)
    fundamentals_text = "\n".join(fundamentals).strip() or "（未提供详细基本面，只能做非常粗略的分析。）"

    print(
        "\n第二步：请粘贴【技术分析相关信息】（例如近期股价走势描述、关键价位、技术指标结论等），然后回车结束：\n"
    )
    technical_raw_lines = []
    while True:
        line = input()
        if line.strip() == "":
            break
        technical_raw_lines.append(line)
    technical_raw = "\n".join(technical_raw_lines).strip() or "（未提供详细技术指标，仅基于基本面做保守推断。）"

    print(
        "\n第三步：请粘贴【舆情 / 新闻摘要】（可以是你手动整理的要点），然后回车结束：\n"
    )
    sentiment_raw_lines = []
    while True:
        line = input()
        if line.strip() == "":
            break
        sentiment_raw_lines.append(line)
    sentiment_raw = "\n".join(sentiment_raw_lines).strip() or "（未提供舆情信息，按中性情绪处理。）"

    llm = build_ollama_chat()
    chains = build_chains(llm)

    print("\n=== [1/4] 基本面 / 证券数据分析 ===\n")
    fundamental_analysis = chains["fundamental"].invoke(
        {"symbol": symbol, "fundamentals": fundamentals_text}
    )
    print(fundamental_analysis)

    print("\n=== [2/4] 技术分析 ===\n")
    technical_analysis = chains["technical"].invoke(
        {
            "symbol": symbol,
            "fundamental_analysis": fundamental_analysis,
            "technical_raw": technical_raw,
        }
    )
    print(technical_analysis)

    print("\n=== [3/4] 舆情分析 ===\n")
    sentiment_analysis = chains["sentiment"].invoke(
        {
            "symbol": symbol,
            "fundamental_analysis": fundamental_analysis,
            "technical_analysis": technical_analysis,
            "sentiment_raw": sentiment_raw,
        }
    )
    print(sentiment_analysis)

    print("\n=== [4/4] 综合交易建议（仅供学习参考，勿作为真实投资建议） ===\n")
    final_suggestion = chains["final"].invoke(
        {
            "symbol": symbol,
            "fundamental_analysis": fundamental_analysis,
            "technical_analysis": technical_analysis,
            "sentiment_analysis": sentiment_analysis,
        }
    )
    print(final_suggestion)


if __name__ == "__main__":
    main()

