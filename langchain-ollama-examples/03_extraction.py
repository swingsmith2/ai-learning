"""
使用 langchain-ollama 做信息抽取（Extraction）的示例。

本文件对应知乎文章《9个范例带你入门langchain》中的：
3）信息抽取（手动格式转换 / 自动格式转换）

说明：
- 手动格式转换：让模型输出“看起来像字典/JSON”的字符串，再用 Python 自己解析。
- 自动格式转换：使用 LangChain 的 StructuredOutputParser，根据 schema 自动解析为 Python dict。

依赖：
  pip install langchain langchain-ollama
"""

from langchain_ollama import ChatOllama
from langchain_classic.output_parsers.structured import StructuredOutputParser, ResponseSchema
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate


def build_ollama_chat() -> ChatOllama:
    """构造 ChatOllama 实例。"""
    return ChatOllama(
        model="llama3.1",
        temperature=0,
        base_url="http://localhost:11434",
    )


def manual_extraction_example():
    """
    手动信息抽取示例：

    需求：从一句话中提取水果名称，并给每个水果分配一个 emoji。
    做法：
    - 用自然语言说明输出格式（“请用 Python 字典形式返回”）。
    - LLM 输出一个字符串形式的字典。
    - 使用 Python 的 eval（或更安全的 json.loads 等）进行解析。
    """
    chat = build_ollama_chat()

    instructions = """
你将得到一段包含多种水果名称的句子，请：
1. 找出所有出现的水果名称（英文）。
2. 为每种水果分配一个合适的 emoji。
3. 使用 Python 字典形式返回结果，例如：
   {"Apple": "🍎", "Pear": "🍐"}
仅返回字典本身，不要加入多余文字。
"""

    fruit_sentence = "Apple, Pear, this is a kiwi and a banana."

    messages = [
        ("system", "你是一个擅长抽取结构化信息的助手。"),
        ("user", instructions + "\n\n句子：" + fruit_sentence),
    ]

    resp = chat.invoke(messages)
    print("=== 手动信息抽取示例（原始字符串） ===")
    print(resp.content)

    # 简单示例中使用 eval，把字符串解析为 Python 对象
    # 注意：生产环境中请务必替换为更安全的解析方式，比如 json.loads 或自定义解析器。
    try:
        data = eval(resp.content)  # noqa: S307 (示例代码，生产环境不建议)
        print("\n=== 解析后的 Python 对象 ===")
        print(data, type(data))
    except Exception as exc:
        print("\n解析失败：", exc)


def structured_extraction_example():
    """
    使用 StructuredOutputParser 的自动结构化抽取示例。

    需求：从一句话中抽取歌手和歌曲名。
    做法：
    - 定义 ResponseSchema，描述要抽取的字段。
    - 通过 StructuredOutputParser 生成“格式说明”（format instructions）。
    - 把格式说明加入 prompt 中，让模型按指定 JSON 格式输出。
    - 使用 output_parser.parse 自动把模型输出解析为 Python dict。
    """
    chat = build_ollama_chat()

    # 1. 定义需要抽取的字段 schema
    response_schemas = [
        ResponseSchema(
            name="artist",
            description="歌手（艺术家）的名称",
        ),
        ResponseSchema(
            name="song",
            description="歌曲名称",
        ),
    ]

    # 2. 基于 schema 构造解析器
    output_parser = StructuredOutputParser.from_response_schemas(response_schemas)

    # 3. 让解析器帮我们生成“格式说明”，告诉 LLM 必须输出什么样的 JSON
    format_instructions = output_parser.get_format_instructions()

    # 4. 构造 ChatPromptTemplate
    prompt = ChatPromptTemplate(
        messages=[
            HumanMessagePromptTemplate.from_template(
                "用户输入一句话，请从中抽取艺术家和歌曲名。\n"
                "{format_instructions}\n"
                "用户输入：{user_prompt}"
            )
        ],
        input_variables=["user_prompt"],
        partial_variables={"format_instructions": format_instructions},
    )

    user_prompt = "I really like So Young by Portugal. The Man"
    formatted = prompt.format_prompt(user_prompt=user_prompt)

    # 5. 调用模型
    resp = chat.invoke(formatted.to_messages())

    print("=== 自动结构化抽取示例（模型原始输出） ===")
    print(resp.content)

    # 6. 使用解析器把输出转成 Python 对象
    try:
        parsed = output_parser.parse(resp.content)
        print("\n=== 解析后的 Python 对象 ===")
        print(parsed, type(parsed))
    except Exception as exc:
        print("\n解析失败：", exc)


if __name__ == "__main__":
    manual_extraction_example()
    print("\n" + "=" * 80 + "\n")
    structured_extraction_example()

