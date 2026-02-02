"""
使用 langchain-ollama 构建一个带记忆的简单聊天机器人（Chatbot）。

本文件对应知乎文章《9个范例带你入门langchain》中的：
8）聊天机器人（Chatbots）

目标：
- 使用 ConversationBufferMemory 维护多轮对话历史；
- 通过 PromptTemplate 定义机器人“性格”（例如：爱讲冷笑话、不太正经等）；
- 使用 LLMChain 把“用户输入 + 历史对话”拼装成 prompt 交给 Ollama 模型。

依赖：
  pip install langchain langchain-ollama
"""

from langchain_ollama import ChatOllama
# LangChain 1.2+ 将许多旧组件迁移到 langchain_classic / langchain_core
from langchain_classic.chains.llm import LLMChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate


def build_ollama_chat() -> ChatOllama:
    """构造 ChatOllama 实例。"""
    return ChatOllama(
        model="llama3.1",
        temperature=0.7,  # 提高一些随机性，让聊天更“有趣”
        base_url="http://localhost:11434",
    )


def build_chatbot_chain() -> LLMChain:
    """
    构造一个带记忆的聊天链。

    关键组件：
    - PromptTemplate：定义系统提示（角色设定）以及插入变量的位置；
    - ConversationBufferMemory：用来记录历史对话内容，作为 {chat_history} 插槽；
    - LLMChain：把 prompt + memory + LLM 组装起来，对外只暴露一个 predict 接口。
    """
    template = """
你是一个有点损、喜欢讲冷笑话但无恶意的聊天机器人。
你的目标不是提供严肃的知识解答，而是把用户的话“歪楼”成幽默吐槽或段子。

下面是你和用户之前的对话记录（可能为空）：
{chat_history}

人类：{human_input}
机器人："""

    prompt = PromptTemplate(
        input_variables=["chat_history", "human_input"],
        template=template,
    )

    # memory_key 必须和 PromptTemplate 里的变量名一致（这里是 chat_history）
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=False,  # 这里直接以字符串形式注入模板即可
    )

    llm = build_ollama_chat()

    chain = LLMChain(
        llm=llm,
        prompt=prompt,
        memory=memory,
        verbose=True,  # 打印 prompt 和中间过程，方便调试
    )

    return chain


def demo_chat():
    """
    简单演示两轮对话，观察记忆效果：
    - 第一轮问一个知识型问题；
    - 第二轮引用第一轮的内容，看机器人能否“记住”。
    """
    chatbot = build_chatbot_chain()

    print("=== 聊天机器人示例（第 1 轮） ===")
    resp1 = chatbot.predict(human_input="梨是水果还是蔬菜？")
    print("机器人：", resp1)

    print("\n=== 聊天机器人示例（第 2 轮） ===")
    resp2 = chatbot.predict(human_input="我刚才问你的那个水果是什么来着？")
    print("机器人：", resp2)


if __name__ == "__main__":
    demo_chat()

