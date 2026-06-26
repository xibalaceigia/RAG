"""
一次性初始化脚本：把本目录下的 尺码推荐.txt 灌入 Chroma 向量库。
用法：在 RAG项目 目录下执行  python init_knowledge.py
（已通过 md5 去重，重复执行不会重复入库）
"""
import os
import config_data as config
from knowledge_data import KnowledgeBaseServe


def main():
    file_path = os.path.join(config.BASE_DIR, "尺码推荐.txt")
    if not os.path.exists(file_path):
        print(f"未找到文件：{file_path}")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    service = KnowledgeBaseServe()
    result = service.upload_by_str(text, "尺码推荐.txt")
    print(result)


if __name__ == "__main__":
    main()
