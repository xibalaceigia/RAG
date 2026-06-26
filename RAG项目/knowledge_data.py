"""
这个文件适用于存数据的时候检查md5是否已经存过，没存过的话存入chroma向量库
不直接使用等于号比较是因为md5可以把不管多长的数据压成32位的，节省空间，效率高
"""
import hashlib
import os
import config_data as config
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter



def check_md5(md5_str:str):
    """
    利用md5检查字符串是否被处理过
    return False未处理过
    """
    if not os.path.exists(config.md5_path):
        with open(config.md5_path, 'w',encoding = 'utf-8'):
            pass
        return False
    else:
        with open(config.md5_path, 'r',encoding = 'utf-8') as f:
            for line in f:
                if line.strip() == md5_str:#每一行末尾都会保留原始的换行符 \n,strip()会去掉两端的空白字符（包括换行符）
                    return True
        return False

def save_md5(md5_str:str):
    """
    将传入的md5字符串保存到文件里
    """
    with open(config.md5_path, 'a',encoding = 'utf-8') as f:
        f.write(md5_str + '\n')

def get_string_md5(input_str:str, encoding = 'utf-8'):
    """
    将传入的字符串转换为md5字符串
    input_str.encode(encoding)：将字符串转为字节串（MD5 需要 bytes 类型）,叫编码；decode反之
    hashlib.md5(...)：创建 MD5 哈希对象
    .hexdigest()：返回 32 位的十六进制字符串
    """
    return hashlib.md5(input_str.encode(encoding)).hexdigest()


class KnowledgeBaseServe(object):
    def __init__(self):
        #如果文件夹不存在，创建文件夹,存在即跳过
        """这个makedirs只能在创建目录的时候用，所以上面文件是先open再close的"""
        os.makedirs(config.persist_directory, exist_ok=True)
        self.chroma = Chroma(
            collection_name = config.collection_name,#数据库表名字
            embedding_function = DashScopeEmbeddings(model = config.embedding_model_name),
            persist_directory = config.persist_directory,#数据库路径
        )  #向量存储的实例，Chroma数据库对象
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size = config.chunk_size,#每段最多多少字符
            chunk_overlap = config.chunk_overlap,#各个段之间重叠多少字符
            separators = config.separators,#自然段落划分的符号
            length_function = len,#计算字符长度的函数
        )  #文本分割器实例

    def upload_by_str(self, data, filename):
        """将传入的字符串向量化，存入向量数据库中"""
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return "内容已经存在，跳过"
        if(len(data) > config.max_split_char_num):
            chunks = self.splitter.split_text(data)
        else:
            chunks = [data]
        """
        下面这段代码使用的是 ChromaDB（一个开源的轻量级向量数据库）的 add_texts 方法。
        它的核心作用是：将分块后的文本存入向量数据库，并自动完成向量化、元数据绑定和索引构建，
        为后续的语义检索（如 RAG 问答）做准备。这里MD5一个数据库，chroma向量一个数据库
        """
        for chunk in chunks:
            self.chroma.add_texts(
                texts = [chunk],#Chroma 要求 texts 必须是 List[str]。虽然循环里每次只处理一个 chunk，但仍需包装成列表 [chunk]
                #metadatas 必须是一个列表，里面每个字典对应 texts 里同位置的 chunk。
                #这里使用for循环，自动一一对应了，但是实际生产开发环境可能一次处理几千条数据，相应时间可能呈指数级增长
                #所以需要使用批量存入的方法，那时需要注意，texts里的chunk和metadataa里的filename要一一对应
                #在实际开发中，除了 source，通常还会加入 page、section、update_time 等字段，
                # 后续检索时就能组合过滤，比如：where={"source": "合同.pdf", "section": "违约责任"}。
                metadatas = [{"source": filename}],
            )
        save_md5(md5_hex)
        return "上传成功"