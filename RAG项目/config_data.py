md5_path = "./md5.text"

#Chroma
collection_name = "RAG"
persist_directory = "./chroma_db"

#spliter
"""当累积到第 950 字左右时（接近 chunk_size=1000），
算法不会直接在第1000个字符处硬切，而是往回扫描，
找最近的一个 separators 符号（比如第 980 字处的 。）。


max_split_char_num 是「递归切分失败时的最终保险丝」：
当所有 separators 都试过了，文本还是超长，
就按这个值强制截断，宁可语义破碎，也不能让程序崩溃。
"""
chunk_size = 1000
chunk_overlap = 100
separators = ["\n\n", "\n", "。", "，", "？", "！", "：", "；", "、", " "]
max_split_char_num = 1000#这是文本分割阈值


similarity_threshold = 1#检索返回匹配的文档数量



embedding_model_name = "text-embedding-v4"#embedding模型名称
chat_model_name = "qwen3-max"#chat模型名称



session_config = {
    "configurable":{
        "session_id":"user_001",
    }
}
