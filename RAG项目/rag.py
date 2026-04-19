from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough,RunnableWithMessageHistory
from vector_stores import Vector_Store_Service
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.output_parsers import StrOutputParser
from file_history_store import get_history
from langchain_core.runnables import RunnableLambda
from operator import itemgetter

"""
这是一个能基于知识库回答问题、还能记住聊天历史的服务。核心就三件事：
用户问一句话 → 去向量库找相关文档片段
把片段 + 历史对话 + 新问题 拼成一段提示词
丢给大模型，让它吐出专业回答
最好还能用 LangChain 的 | 管道优雅地串起来。
"""

def print_prompt(prompt):
    print("="*100)
    print(prompt.to_string())
    print("="*100)
    return prompt

class RagService(object):
    def __init__(self):
        self.vector_service = Vector_Store_Service(
            embedding = DashScopeEmbeddings(model = config.embedding_model_name),
        )
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", "以我提供的已知参考资料为主，简洁专业的回答用户问题。参考资料：{context}。"),
            ("system","并且我提供对话历史如下:"),
            MessagesPlaceholder('history'),
            ("user", "请回答用户提问：{input}"),
        ])
        self.chat_model = ChatTongyi(model = config.chat_model_name)
        self.chain = self.__get_chain()#因为这句话，所以是RagService().chain.invoke而不是conversation_chain.invoke

    #双下划线 __ 是 Python 的私有方法标记
    def __get_chain(self):#拼装流水线
        """获取最终执行链"""
        retriver = self.vector_service.get_retriver()
        def format_document(docs:list[Document]):
            if not docs:
                return "无相关参考资料"
            formatted_str = ""
            for doc in docs:
                formatted_str += f"文档片段:{doc.page_content}\n文档元数据:{doc.metadata}\n\n"
            return formatted_str
        """
        RunnableLambda 是 LangChain 中一个非常有用的工具，
        它的核心作用就是把一个普通的 Python 函数包装成一个 LangChain 可运行的 “Runnable” 对象，
        这样这个函数就能无缝地参与到 | 管道连接的调用链中。
        """
        #检查用的
        # def format_for_retriver(value:dict) -> str:
        #     print("------------------------------",value)
        #     return value["input"]
        # def format_for_prompt_template(value:dict) -> str:
        #     new_value = {}
        #     new_value["input"] = value["input"]["input"]
        #     new_value["context"] = value["context"]
        #     new_value["history"] = value["input"]["history"]
        #     return new_value
            #根据用户输入的字符串先在向量数据库中检索相关文档retriver，然后将检索到的文档和用户输入合并成一个字符串作为新输入。
            # format_document是把检索到的list[Document]对象变成字符串
            # 为什么 StrOutputParser() 加括号？
            # 因为 StrOutputParser 是一个类，需要实例化才能得到 Runnable 对象
        # chain = (
        #     {"input" : RunnablePassthrough(), "context": RunnableLambda(format_for_retriver) | retriver | format_document}
        #     | RunnableLambda(format_for_prompt_template) | self.prompt_template
        #     | print_prompt | self.chat_model | StrOutputParser()
        # )
        chain = (
            {
                "input": itemgetter("input"),          # 👈 直接取字符串，不套娃
                "context": itemgetter("input") | retriver | format_document,
                "history": itemgetter("history")       # 👈 直接把 history 提到顶层
            }
            | self.prompt_template | print_prompt | self.chat_model | StrOutputParser()
        )
        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key = 'input',
            history_messages_key = 'history',
        )
        return conversation_chain
if __name__ == "__main__":
    #session_id配置
    session_config = {
        "configurable":{
            "session_id": "user_001",
        }
    }
    res = RagService().chain.invoke({"input":"我体重180斤，尺码推荐"},session_config)
    print(res)