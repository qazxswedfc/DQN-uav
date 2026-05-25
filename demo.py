# -*- coding: utf-8 -*-
"""
独立脚本：基于 LangChain 调用通义对话 API 的示例（与 ADWPSO-DQN 训练无关）。

保留用途：演示流式输出与 Prompt 模板；运行前需配置有效模型名与网络/密钥。
"""
from langChain_community.chat_models.tongyi import ChatTongyi
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage

#from langchain_ollama import Chatollama
model = ChatTongyi(model="")
message = [
    SystemMessage(content = "你是一个边塞诗人。"),
    HumanMessage(content =""),
    AIMessage(content="锄禾日当午，汗滴禾下土"),
    HumanMessage(content="按照上一个回复格式，再写一首诗")
]

messages = [
    # SystemMessage(content = "你是一个边塞诗人。"),
    # HumanMessage(content =""),
    # AIMessage(content="锄禾日当午，汗滴禾下土"),
    # HumanMessage(content="按照上一个回复格式，再写一首诗")
    # 动态，运行时转换为静态，可以替换占位词
    {"system","你是一个{name}诗人"},
    {"human","写一首诗"},
    {"ai","示例"}
]


res = model.stream(input=message)

for chunk in res:
    print(chunk.content,end="",flush=True)


# 
from langchain_core.prompts import PromptTemplate
from  langchain_community.llms.tongyi import Tongyi

prompt_template = PromptTemplate.from_template(
    "我的邻居姓{lastname},性别{gender}"
)

prompt_text= prompt_template.format(lastname = "",gender="")

model = Tongyi(model="")
res = model.invoke(input = prompy_text)
print(res)

chain = prompt_template | model

res = chain.invoke(input = {"lastname":"z","gender":"女儿"})

print(res)


from langchain_core.prompts import FewShotPromptTemplate

example_template=PromptTemplate.from_template("单词:{word},反义词:{antonym}")

example_data = {
    {"word":"","antonym":""},
    {"wore":"","antonym":""}
}

few_shot_prompt = FewShotPromptTemplate(
    example_prompt =example_template,
    example = example_data,
    prefix = "告知我单词的反义词，我提供以下示例：",
    suffix= "基于前面的示例告知我：{input_word}的反义词",
    input_variables = ['input_work']   #声明再前缀或者后缀所需要注入的变量名
)

prompt_text =few_shot_prompt.invoke(input={"input_word":"左"}).toString()

model = Tongyi(model="")
print(model.invke(input = prompt_text))


model = ChatTongyi(model = "")
# 构建提示词
prompt = ChatPromptTemplate.from_message(
    [
        {"system","参考资料{context}"},
        {"user","用户提问{input}"}
    ]
)

# 文本嵌入模型结合向量存储
vector_store=InMemoryVectorStore(embedding=DashScopEmbedding(model=""))

vector_store.add_text(["","",""])

input_text=""

res = vector_store.similarity_search(input_text,2)

for doc in res:
    doc.page_content

chain = prompt|model|StrOutputPsarser()

chain.invoke({"input":input_text,"context":doc})