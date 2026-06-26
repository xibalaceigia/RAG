import os,json
import config_data as config
from typing import Sequence
from langchain_core.messages import BaseMessage, message_to_dict,messages_from_dict
#message_to_dict() 将单个消息对象(BaseMessage实例)转换为单个字典
#messages_from_dict()将字典列表转换成消息列表
#AIMessage，HumanMessage，SyetemMessage都是BaseMessage的子类
from langchain_core.chat_history import BaseChatMessageHistory




from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory



def get_history(session_id):
    return FileChatMessageHistory(session_id,config.chat_history_dir)
"""
✅ 你只需提供“怎么存、怎么读”的实现（实现 BaseChatMessageHistory 接口）
✅ 剩下的“什么时候读、什么时候写、拼什么消息、转什么格式”全部由框架自动接管


add_messages和messages都是写好放在这里就行，名字不能改，框架会在正确的时候自动调用
"""
class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self,session_id,storage_path):
        self.session_id = session_id
        self.storage_path = storage_path
        #完整文件路径,join是拼接路径的
        self.file_path = os.path.join(self.storage_path,self.session_id)
        #确保文件夹路径存在
        os.makedirs(os.path.dirname(self.file_path),exist_ok=True)
        #Sequence是一个抽象数据结构，可以是list，tuple等。这里加冒号的意义是指明messages的类型是什么
        #使用Sequence[BaseMessage]而不是直接用BaseMessage是因为想一次传入多个，比如
        '''
        msg2 = AIMessage(content="你好！有什么可以帮助你的？")
        msg3 = HumanMessage(content="帮我查天气")
        history.add_messages([msg2, msg3]) #这里就相当于一次传入了两个消息
        '''
    def add_messages(self,messages:Sequence[BaseMessage]) -> None:
        #这里不直接把新的message写进去，而是先把他们变成一个整体的列表，再一个一个字典重新写进去
        #是因为JSON不支持直接追加（需要修改文件结构），追加会破坏JSON格式
        """
        self.messages 是 @property，会自动从文件读取,就是下面那个我们自己写的messages函数
        self.messages是一个list[BaseMessage]类型对象
        这里再加一个list不会由[]变成[[]]，因为使用list()不会直接嵌套,这里是创建一个新的列表，这样原本的
        self.messages就不会因传入的messages改变了
        """
        all_messages = list(self.messages)#已有的消息列表
        """
        因为输入的是list[BaseMessage]类型对象，所以原数据需要转换成list[BaseMessage]类型对象,这样方便extend

        message必须写成对象用self.message调用，方法上必须加@property装饰器！！！！！！
        因为 LangChain 是事件驱动/管道驱动的。你调用 conversation_chain.invoke(...) 后，控制权就交给了框架。框架会在内部自动：
            1.调 get_history() 拿到你的实例
            2.读 .messages 获取旧历史
            3.拼上用户新问题
            4.调大模型
            5.拿到回答后，调 .add_messages() 把新对话存回去
        整个过程你的代码不参与调度，你只提供“零件”。零件的接口形状（名字、参数类型、返回值）必须和框架的图纸完全一致，否则装不上。
        """
        all_messages.extend(messages)#将新传入的消息列表添加到已有的消息列表中
        #接下来把数据写入本地文件中
        #如果直接写，all_messages现在是一个类的实例对象，写入文件的全是二进制没法看
        #所以先转换成字典格式，这样就能转换成json格式了，json格式能看
        #官方给了message_to_dict()函数，可以把单个消息对象转换为单个字典
        new_message = []
        for message in all_messages:
            new_message.append(message_to_dict(message))
        #新的写法是这样：new_message = [message_to_dict(message) for message in all_messages]
        #将数据写入文件
        with open(self.file_path,'w',encoding='utf-8') as f:
            #json.dump()函数将new_message列表写入文件
            json.dump(new_message,f)
    @property  # 将方法装饰为属性，可以像访问属性一样调用（不需要加括号）
    def messages(self) -> list[BaseMessage]:
        # 当前文件存储格式为 list[字典]，需要转换为 list[BaseMessage] 对象
        try:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                # json.load(f) 函数将文件中的JSON格式数据转换为Python对象
                # 文件内容：JSON字符串 '[{"type": "HumanMessage", "content": "你好"}]'
                # 转换结果：list[dict] [{"type": "HumanMessage", "content": "你好"}]
                # messages_from_dict() 将 list[字典] 转换为 list[BaseMessage]
                return messages_from_dict(json.load(f))  # 返回 list[BaseMessage]
        except FileNotFoundError:
            # 文件不存在时（首次运行）返回空列表
            return []
    def clear(self) -> None:
        with open(self.file_path,'w',encoding='utf-8') as f:
            json.dump([],f)#清空文件内容




# model = ChatTongyi(model="qwen3-max")

# chat_prompt = ChatPromptTemplate.from_messages(
#     [
#         ('system','你需要根据历史对话回答问题，历史对话：'),
#         MessagesPlaceholder('chat_history'),
#         ('human','请回答以下问题{input}')
#     ]
# )
# str_parser = StrOutputParser()

# def print_prompt(full_prompt):
#     print('='*20,full_prompt.to_string(),'='*20)
#     return full_prompt
# # print_prompt() 会在定义链时就执行，而不是在调用时执行
# # 这会导致错误，因为 print_prompt() 没有参数
# # print_prompt 作为函数对象被保存，等待链执行时调用
# base_chain = chat_prompt | print_prompt | model | str_parser



# def get_history(session_id):
#     return FileChatMessageHistory(session_id,'./chat_history')

# conversation_chain = RunnableWithMessageHistory(
#     base_chain,
#     #这里也是传递函数对象，而不是调用它。
#     get_history,
#     input_messages_key = 'input',
#     history_messages_key = 'chat_history',
# )

# if __name__ == '__main__':
#     config_user1 = {
#         "configurable":{
#             "session_id":"user_001"
#         }
#     }
#     # 用户1的对话
#     #config_user1 = {"configurable": {"session_id": "user_001"}}
#     #res1 = conversation_chain.invoke({'input': '我叫小明'}, config_user1)

#     # 用户2的对话（独立的历史记录）
#     #config_user2 = {"configurable": {"session_id": "user_002"}}
#     #res2 = conversation_chain.invoke({'input': '我叫小红'}, config_user2)

#     # 再次用用户1的配置，会记得之前的历史
#     #res3 = conversation_chain.invoke({'input': '我叫什么名字'}, session_config)
#     res = conversation_chain.invoke({'input':'小明有2只猫'},config_user1)
#     print('第一次执行：',res)
#     res = conversation_chain.invoke({'input':'小明有1只狗'},config_user1)
#     print('第二次执行：',res)
#     res = conversation_chain.invoke({'input':'小明有几只宠物'},config_user1)
#     print('第三次执行：',res)