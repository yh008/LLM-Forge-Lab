from __future__ import annotations


def run_langchain(topic: str) -> dict[str, object]:
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnableLambda

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是 LangChain 学习助手，用中文给出三点。"),
                ("user", "主题：{topic}"),
            ]
        )
        fake_model = RunnableLambda(lambda messages: f"LangChain chain 已收到：{messages.to_string()}")
        chain = prompt | fake_model | StrOutputParser()
        output = chain.invoke({"topic": topic})
        return {"output": output, "used_langchain": True}
    except Exception as exc:
        return {"output": f"LangChain fallback: {topic}", "used_langchain": False, "error": str(exc)}

