import streamlit as st
from rag import RagService
import config_data as config
# """标题"""
st.title("智能客服")

# """分隔符"""
st.divider()
#"""st.session_state 是挂在「这次会话」上的字典，跨多次重跑还在。"""
if "message" not in st.session_state:
    st.session_state["message"] = [{"role":"assistant","content":"你好，有什么可以帮助你？"}]
# """在最下方添加用户输入栏"""
prompt = st.chat_input("请输入问题")
#"""RagService() 里面会：连 Chroma、建 embedding、拼 ChatTongyi、组装整条 LangChain——重且没必要每点一下就做一次。"""
if "rag" not in st.session_state:
    st.session_state["rag"] = RagService()

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

if prompt:
    # """在页面输出用户的提问"""
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role":"user","content":prompt})
    ai_res_list = []
    #为什么使用with:用户体验刚需：大模型流式生成通常需要 2~10 秒。如果不给等待提示，用户会以为页面卡死，疯狂重复点击或刷新。
    #免手动管理生命周期：传统写法需要手动 start() 和 stop()，极易漏写或异常时无法关闭
    with st.spinner("思考中..."):
        res_stream = st.session_state["rag"].chain.stream({"input":prompt}, config.session_config)


        # """yield,因为流式输出不能像invoke那样直接把得到的对象存进历史，所以需要抓包,看这个ai_res_list = []"""
        #抓包：可以理解为一个透明管道，在数据流经它时，顺手抄一份存起来，再把原件继续往下传：
        def capture(generator,cache_list):
            for chunk in generator:
                cache_list.append(chunk)
                yield chunk


        st.chat_message("assistant").write_stream(capture(res_stream,ai_res_list))
        st.session_state["message"].append({"role":"assistant","content":"".join(ai_res_list)})