from langchain_community.vectorstores import Chroma
import config_data as config
"""这个文件向链提供检索向量数据库chroma的检索器"""



class Vector_Store_Service(object):
    def __init__(self, embedding):
        self.embedding = embedding
        self.vector_store = Chroma(
            collection_name = config.collection_name,#确保重启服务后向量数据不丢失，且不同业务可用不同 collection_name 隔离
            embedding_function = self.embedding,#指定将文本转换为向量（数值表示）的嵌入模型。
            persist_directory = config.persist_directory,#指定向量数据库的持久化存储目录
        )
        """retriver是Runnable的子类"""
    def get_retriver(self):#返回一个检索器对象，方便加入链
        return self.vector_store.as_retriever(search_kwargs={"k": config.similarity_threshold})
