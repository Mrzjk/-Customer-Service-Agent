import logging
import json
import json_repair
from multiprocessing import context
import random
from typing import Literal,Annotated,List
from pydantic import BaseModel,Field
from langgraph.types import interrupt,Command
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain.tools import tool,ToolRuntime
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langgraph.config import get_stream_writer
from langchain.messages import RemoveMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.messages import AnyMessage

from config import mcp_config

from state import SellState
from prompts import GREETING_PROMPT1, GREETING_PROMPT2, GREETING_PROMPT3, GREETING_PROMPT4, GREETING_PROMPT5
from prompts import JUDGE_INTENTION_PROMPT
from prompts import SYSTEM_PROMPT
from prompts import RAG_PROMPT,SEARCH_SYNTHESIZE_PROMPT
from formats import UserIntentFormat
from langchain_chroma import Chroma
from log_utils import AgentLogger
logger = AgentLogger()
#### 本地模型
#chat_model = ChatOpenAI(
#    base_url="http://localhost:9999/v1",
#    api_key="token-abc123",
#model="/opt/nlp/MODELS/Qwen/Qwen3-32B",
#   temperature=0.5,
#    max_retries=3
#)
chat_model = ChatOpenAI(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="your_api_key",
        model="qwen3-max",
        temperature=0.5,
        max_retries=3)
embedding = OpenAIEmbeddings(
            base_url="http://localhost:9998/v1",
            api_key="emb-token-abc123",
            model="/data/jiku.zhao/model/Qwen3-Embedding-8B",
    )
# mcp 工具 
mcp_tools = None
@tool
async def search_comparsion_procution(
        query:Annotated[str,Field(...,description="用户查询妙界产品相关的竞品")]
        ):
    """
    查询妙界产品的竞品信息。
    
    该工具会使用搜索引擎获取与妙界产品相关的竞品资料，
    并返回包含标题与内容的整理后文本，供后续对比分析使用。
    """
    from tavily import TavilyClient
    logger.info("[search_comparsion_procution]工具执行")
    tavily_client = TavilyClient(api_key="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")
    response = tavily_client.search(query,max_results=5,search_depth="advanced")
    search_content=""
    for res in response['results']:
        search_content += f"标题:{res['title']}\n内容:{res['content']}\n\n"
    logger.debug(f"[search_comparsion_procution]工具执行结果:{search_content}")
    return search_content
# 定义工具
@tool
async def search_production_knowledge(
    query: Annotated[str, Field(..., description="用户询问关于妙界产品相关的问题")],
    runtime: ToolRuntime,
):
    """
    异步搜索妙界产品相关知识
    :param query: 用户的查询问题
    :return: 查询结果
    """
    logger.info(f"[知识检索节点] 开始处理用户查询: {query}")

    try:
        # 初始化向量存储
        global embedding
        logger.info("[知识检索节点] 初始化Chroma向量存储")
        vectorstore = Chroma(persist_directory="./knowledge/chroma_db", embedding_function=embedding)

        # 执行相似度搜索
        logger.info("[知识检索节点] 执行相似度搜索")
        relate_docs = vectorstore.similarity_search(query, k=3)
        search_content = ""
        for doc in relate_docs:
            search_content+=doc.page_content
        logger.info(f"[知识检索节点] 检索到 {len(relate_docs)} 个相关文档")

        logger.info(f"[知识检索节点] 检索结果详情: {relate_docs}")
        #print(search_content)
        # 准备流式写入器
        stream_writer = runtime.stream_writer
        full_content = ""

        # 调用模型生成响应
        logger.info("[知识检索节点] 调用模型生成响应")
        prompt_content = RAG_PROMPT.format(context=search_content, question=query)
        logger.debug(f"[知识检索节点] RAG提示词内容长度: {len(prompt_content)} 字符")

        async for chunk in  chat_model.astream([HumanMessage(content=prompt_content)]):
            if chunk.content:
                stream_writer(chunk.content)
                full_content += chunk.content

        logger.info(f"[知识检索节点] 成功生成响应，总字符数: {len(full_content)}")
        logger.info(f"[知识检索节点] 完整响应内容: {full_content}")
        return full_content
    except Exception as e:
        logger.info(f"[知识检索节点] 处理过程中发生错误: {str(e)}", exc_info=True)
        raise

# 绑定到模型

# 1. 问候节点
async def greeting_node(state: SellState):
    logger.info("[问候节点] 开始执行问候节点")

    # 记录传入状态信息
    logger.debug(f"[问候节点] 接收到的状态: {state}")

    # 从预定义的问候语中随机选择一个
    greetings = [
        GREETING_PROMPT1,
        GREETING_PROMPT2,
        GREETING_PROMPT3,
        GREETING_PROMPT4,
        GREETING_PROMPT5
    ]
    greeting = random.choice(greetings)
    logger.info(f"[问候节点] 选中的问候语类型: GREETING_PROMPT{greetings.index(greeting)+1}")
    logger.debug(f"[问候节点] 问候语内容: {greeting}")

    # 创建系统消息
    system_message = SystemMessage(content=SYSTEM_PROMPT)
    logger.debug(f"[问候节点] 系统提示词长度: {len(SYSTEM_PROMPT)} 字符")

    # 发��问候语到流
    stream_writer = get_stream_writer()
    stream_writer(greeting)
    logger.info(f"[问候节点] 已发送问候语到流，内容长度: {len(greeting)} 字符")

    # 返回更新后的状态
    result = {"messages": [system_message, AIMessage(content=greeting)]}
    logger.debug(f"[问候节点] 返回结果消息数量: {len(result['messages'])}")
    logger.info("[问候节点] 问候节点执行完成")

    return result

# 2. 接收用户输入节点
async def approval_node(state: SellState) -> dict:
    logger.info("[用户输入节点] 开始等待用户输入")

    # 记录当前状态信息
    logger.debug(f"[用户输入节点] 当前状态: {state}")

    # 等待用户输入
    user_input = interrupt("用户:")
    logger.info(f"[用户输入节点] 收到用户输入，长度: {len(user_input)} 字符")
    logger.debug(f"[用户输入节点] 用户输入内容: {user_input}")

    # 验证输入
    if not user_input or user_input.strip() == "":
        logger.warning("[用户输入节点] 用户输入为空或仅包含空白字符")

    # 创建人类消息对象
    human_message = HumanMessage(content=user_input)
    logger.debug(f"[用户输入节点] 创建人类消息对象，消息类型: {type(human_message)}")

    # 返回更新后的状态
    result = {"user_input": user_input, "messages": [human_message]}
    logger.debug(f"[用户输入节点] 返回结果包含 {len(result['messages'])} 条消息")
    logger.info("[用户输入节点] 用户输入节点执行完成")

    return result

# 3. 判断用户意图
async def judge_intention(state: SellState) -> dict:
    logger.info("[意图识别节点] 开始执行用户意图识别")

    # 记录输入状态
    logger.debug(f"[意图识别节点] 输入状态消息数量: {len(state.get('messages', []))}")

    try:
        # 创建提示模板
        logger.debug("[意图识别节点] 创建意图判断提示模板")
        prompt = PromptTemplate(
            input_variables=["messages"],
            template=JUDGE_INTENTION_PROMPT,
            partial_variables={
                "json_format": UserIntentFormat.model_json_schema()
            }
        )

        # 创建解析器
        logger.debug("[意图识别节点] 创建JSON输出解析器")
        parser = JsonOutputParser(pydantic_object=UserIntentFormat)

        # 构建处理链
        logger.debug("[意图识别节点] 构建处理链")
        chain = prompt | chat_model

        # 调用模型
        logger.info("[意图识别节点] 调用模型进行意图识别")
        response = await chain.ainvoke({"messages": state["messages"]})
    
        logger.debug(f"[意图识别节点] 模型响应内容长度: {len(response.content)} 字符")
        logger.debug(f"[意图识别节点] 模型原始响应: {response.content}")

        # 解析响应
        logger.debug("[意图识别节点] 解析模型响应")
        def safe_parse_response(response_content):
            # 先去掉 ```json ``` 包裹
            cleaned = response_content.replace("```json", "").replace("```", "").strip()
    
            # 尝试用 json_repair.loads 解析
            try:
                return json_repair.loads(cleaned)
            except Exception:
             # 如果解析失败，尝试转换为数字或布尔
                cleaned_lower = cleaned.lower()
                if cleaned_lower == "true":
                    return True
                elif cleaned_lower == "false":
                    return False
                else:
                    try:
                        if "." in cleaned:
                            return float(cleaned)
                        else:
                            return int(cleaned)
                    except ValueError:
                # 都不是的话，返回原始字符串
                        return cleaned
        parsed_response = safe_parse_response(response.content)
        if isinstance(parsed_response, dict):
            user_intent = parsed_response['intent']
        else:
            user_intent = int(parsed_response)

        # 记录识别结果
        logger.info(f"[意图识别节点] 用户意图识别完成，识别结果: {user_intent} ({type(user_intent)})")

        # 验证意图值
        if not isinstance(user_intent, (int, str)):
            logger.warning(f"[意图识别节点] 意图值类型异常: {type(user_intent)}")

        # 返回结果
        result = {"user_intent": int(user_intent)}
        print(result)
        logger.debug(f"[意图识别节点] 返回结果: {result}")
        logger.info("[意图识别节点] 意图识别节点执行完成")

        return result
    except Exception as e:
        logger.error(f"[意图识别节点] 意图识别过程中发生错误: {str(e)}", exc_info=True)
        # 返回默认意图值
        logger.warning("[意图识别节点] 返回默认意图值 3 (UNKNOWN)")
        return {"user_intent": 3}

# 4. 路由节点
async def intention_router(state: SellState) -> Command[Literal[
    'chat_model_node',
    'comparsion_node',
    'soft_rejection_node',
    'hard_rejection_node',
    'purchase_intent_node',
    'purchase_node',
    'unknown_node',
    'product_inquery_node',
    '__end__']]:
    logger.info("[路由节点] 开始执行意图路由")

    # 记录输入状态
    logger.debug(f"[路由节点] 输入状态: {state}")

    # 获取用户意图
    user_intent = state['user_intent']
    logger.info(f"[路由节点] 用户意图编号: {user_intent}")

    # 初始化变量
    update = {}
    goto = None
    purchase_intent = state['purchase_intent']

    logger.info(f"[路由节点] 开始根据意图编号 {user_intent} 进行路由决策")

    # 根据 JUDGE_INTENTION_PROMPT 中的意图编号进行路由
    # 1. GREETING —— 打招呼、寒暄、确认是否在线
    # 2. SMALL_TALK —— 闲聊、模糊态度、非明确业务内容
    # 3. UNKNOWN —— 内容过短、无意义、无法判断
    # 4. INQUIRY_FEATURE —— 询问产品功能、用途、能力
    # 5. INQUIRY_PRICE —— 询问价格、套餐、收费
    # 6. DEMO_REQUEST —— 请求演示、试用、Demo
    # 7. COMPARISON —— 对比竞品、犹豫型问题
    # 8. PURCHASE_INTENT —— 有购买兴趣但未确认
    # 9. PURCHASE_CONFIRM —— 明确要买 / 怎么下单
    # 10. SUPPORT_REQUEST —— 技术支持、使用问题
    # 11. FEEDBACK —— 建议、评价、吐槽（非拒绝）
    # 12. SOFT_REJECTION —— 暂时不需要、观望、委婉拒绝
    # 13. HARD_REJECTION —— 明确拒绝、情绪强烈、要求停止

    if user_intent in [1, 2]:  # GREETING, SMALL_TALK
        logger.debug(f"[路由节点] 匹配到意图 [1, 2] (GREETING, SMALL_TALK)，路由到 chat_model_node")
        goto = "chat_model_node"
    elif user_intent == 3:  # UNKNOWN
        logger.debug(f"[路由节点] 匹配到意图 3 (UNKNOWN)，路由到 unknown_node")
        goto = "unknown_node"
    elif user_intent in [4, 5]:  # INQUIRY_FEATURE, INQUIRY_PRICE
        logger.debug(f"[路由节点] 匹配到意图 [4, 5] (INQUIRY_FEATURE, INQUIRY_PRICE)，路由到 product_inquiry_node")
        goto = "product_inquery_node"
    elif user_intent in [6, 10, 11]:  # DEMO_REQUEST, COMPARISON, SUPPORT_REQUEST, FEEDBACK
        logger.debug(f"[路由节点] 匹配到意图 [6, 10, 11] (DEMO_REQUEST, SUPPORT_REQUEST, FEEDBACK)，路由到 chat_model_node")
        goto = "chat_model_node"
    elif user_intent == 7: # 要寻求竞品
        logger.debug(f"[路由节点] 匹配到意图 7 COMPARISON")
        goto = "comparsion_node"
    elif user_intent in [8,9]:  # PURCHASE_INTENT
        logger.debug(f"[路由节点] 匹配到意图 8 (PURCHASE_INTENT)，设置 purchase_intent=True 并路由到 purchase_intent_node")
        purchase_intent = True
        goto = "purchase_intent_node"  # 进一步确认购买意向
    elif user_intent == 9:  # PURCHASE_CONFIRM
        logger.debug(f"[路由节点] 匹配到意图 9 (PURCHASE_CONFIRM)，路由到 purchase_node")
        goto = "purchase_node"
    elif user_intent == 12:  # SOFT_REJECTION
        logger.debug(f"[路由节点] 匹配到意图 12 (SOFT_REJECTION)")
        purchase_intent = False
        try_count = state.get('try_count', 0)
        threshold = state.get('threshold_refusal_count', 3)
        logger.debug(f"[路由节点] 当前拒绝次数: {try_count}, 拒绝阈值: {threshold}")
        if try_count < threshold:
            logger.debug(f"[路由节点] 拒绝次数未达阈值，路由到 soft_rejection_node 并增加计数")
            goto = "soft_rejection_node"
            update = {"try_count": try_count + 1}
        else:
            logger.debug(f"[路由节点] 拒绝次数已达阈值，路由到 hard_rejection_node")
            goto = "hard_rejection_node"
    elif user_intent == 13:  # HARD_REJECTION
        logger.debug(f"[路由节点] 匹配到意图 13 (HARD_REJECTION)，路由到 __end__")
        purchase_intent = False
        goto = "hard_rejection_node"
    else:
        logger.warning(f"[路由节点] 未匹配到任何已知意图 {user_intent}，使用兜底处理路由到 unknown_node")
        goto = "unknown_node"  # 兜底处理

    # 处理购买意图,如果用户询问产品功能,则需要跳转到rag,并且用户没寻求竞品相比的问题
    if user_intent not in [4,5,7,3] and purchase_intent:
        logger.debug(f"[路由节点] purchase_intent 为 True，强制路由到 purchase_node")
        goto = "purchase_intent_node"
        update['try_count']=0
    # 更新状态
    update["purchase_intent"] = purchase_intent
    logger.debug(f"[路由节点] 更新状态: {update}")

    # 记录最终路由决策
    logger.info(f"[路由节点] 最终路由决策 - 用户意图: {user_intent}, 目标节点: {goto}, 状态更新: {update}")

    # 创建并返回命令
    command = Command(goto=goto, update=update)
    logger.debug(f"[路由节点] 创建命令对象: {command}")
    logger.info("[路由节点] 意图路由执行完成")

    return command


async def chat_model_node(state:SellState)->dict:
    logger.info("[聊天模型节点] 开始执行聊天模型节点")

    # 记录输入状态
    logger.debug(f"[聊天模型节点] 输入状态: {state}")

    # 调用模型
    logger.debug("[聊天模型节点] 调用exe_model函数")
    my_stream_writer = get_stream_writer()
    full_content = ""

    logger.info("[模型节点] 开始流式调用模型")
    async for chunk in chat_model.astream(state["messages"]):
        if chunk.content:
            full_content += chunk.content
            my_stream_writer(chunk.content)
            # 记录每个块的处理
            logger.debug(f"[模型节点] 接收到模型响应块，长度: {len(chunk.content)} 字符")

    logger.info(f"[模型节点] 模型调用完成，总响应长度: {len(full_content)} 字符")
    logger.debug(f"[模型节点] 完整响应内容: {full_content}")

    result = {"messages": [AIMessage(content=full_content)]}
    
    logger.info("[聊天模型节点] 聊天模型节点执行完成")

    return result

async def soft_rejection_node(state:SellState)->dict:
    logger.info("[软拒绝节点] 开始执行软拒绝节点")

    # 记录输入状态
    logger.debug(f"[软拒绝节点] 输入状态: {state}")
    my_stream_writer = get_stream_writer()
    full_content = ""

    logger.info("[模型节点] 开始流式调用模型")
    async for chunk in chat_model.astream(state["messages"]):
        if chunk.content:
            full_content += chunk.content
            my_stream_writer(chunk.content)
            # 记录每个块的处理
            logger.debug(f"[模型节点] 接收到模型响应块，长度: {len(chunk.content)} 字符")

    logger.info(f"[软拒绝节点]模型输出:{full_content}")
    ai_message = AIMessage(content=full_content)
    return {"messages":[ai_message] }
# 明确拒绝 / 情绪强烈 / 要求停止 → 立即终止会话
async def hard_rejection_node(state: SellState) -> dict:
    """
    HARD_REJECTION 节点：
    - 向用户表达尊重与止损
    - 明确结束对话
    - 不再引导、不再追问、不再推销
    """
    stream_writer = get_stream_writer()
    logger.info("[硬拒绝节点] 开始执行硬拒绝节点")

    # 记录输入状态
    logger.debug(f"[硬拒绝节点] 输入状态: {state}")

    ai_message = AIMessage(
        content="已了解您的意思，这边不再打扰您。祝您生活愉快。"
    )
    stream_writer("已了解您的意思，这边不再打扰您。祝您生活愉快。")
    logger.warning(
        "[拒接节点][HARD_REJECTION] 用户明确拒绝，Agent 已终止对话"
    )
    # 记录返回的消息
    logger.debug(f"[硬拒绝节点] 创建AI消息: {ai_message.content}")
    logger.debug(f"[硬拒绝节点] 消息类型: {type(ai_message)}")
    result = {"messages": [ai_message],"over":True}
    logger.debug(f"[硬拒绝节点] 返回结果消息数量: {len(result['messages'])}")
    logger.info("[硬拒绝节点] 硬拒绝节点执行完成")
    return result
# 兜底意图，未知意图节点
async def unknown_node(state: SellState) -> dict:
    logger.info("[未知节点] 开始执行未知意图节点")

    # 记录输入状态
    logger.debug(f"[未知节点] 输入状态: {state}")

    stream_writer = get_stream_writer()
    UNKNOWN_RESPONSES = [
        "我这边还没太明白您的意思，可以稍微具体一点吗？",
        "方便简单描述一下您想了解的问题吗？我来帮您看看。",
        "您是想了解功能、价格，还是使用方面的问题呢？",
        "可以多说一点吗？这样我更好帮您。",
        "我可能理解得不太准确，您是指哪一部分呢？"
    ]

    # 随机选择一个未知响应
    ai_content = random.choice(UNKNOWN_RESPONSES)
    logger.info(f"[未知节点] 选择的未知响应: {ai_content}")
    logger.debug(f"[未知节点] 可选响应数量: {len(UNKNOWN_RESPONSES)}")

    # 创建AI消息
    ai_message = AIMessage(content=ai_content)
    logger.debug(f"[未知节点] 创建AI消息对象，消息类型: {type(ai_message)}")

    # 写入流
    stream_writer(ai_content)
    logger.debug(f"[未知节点] 已将响应写入流，内容长度: {len(ai_content)} 字符")

    logging.warning("[未知节点] 无法理解用户意图，已发送提示消息,跳转到用户输入节点")

    result = {"messages": [ai_message]}
    logger.debug(f"[未知节点] 返回结果消息数量: {len(result['messages'])}")
    logger.info("[未知节点] 未知意图节点执行完成")

    return result
# 用户有了购买的意图
async def purchase_intent_node(state: SellState) -> dict:
    logger.info("[购买意图节点] 开始执行购买意图节点")

    # 记录输入状态
    logger.debug(f"[购买意图节点] 输入状态: {state}")

    # 调用模型
    logger.debug("[购买意图节点] 调用model")
    my_stream_writer = get_stream_writer()
    full_content=""

    logger.info("[模型节点] 开始流式调用模型")
    async for chunk in chat_model.astream(state["messages"]):
        if chunk.content:
            full_content += chunk.content
            my_stream_writer(chunk.content)
            # 记录每个块的处理
            logger.debug(f"[模型节点] 接收到模型响应块，长度: {len(chunk.content)} 字符")

    logger.info(f"[模型节点] 模型调用完成，总响应长度: {len(full_content)} 字符")
    logger.debug(f"[模型节点] 完整响应内容: {full_content}")
    result = {"messages": [AIMessage(content=full_content)]}
    #logger.debug(f"[模型节点] 返回结果消息数量: {len(result['messages'])}")
    # 记录响应
    logger.debug(f"[购买意图节点] 模型响应结果: {result}")
    return result

# 用户确定购买产品节点
async def purchase_node(state: SellState) -> dict:
    logger.info("[购买节点] 开始执行购买节点")

    # 记录输入状态
    logger.debug(f"[购买节点] 输入状态: {state}")

    my_stream_writer = get_stream_writer()

    # 发送购买成功消息
    purchase_message = "感谢您购买我们的产品，祝您生活愉快。请您添加企业微信：miaojie666"
    my_stream_writer(purchase_message)
    result = {"messages": [AIMessage(content=purchase_message)],"over":True}
    logger.info(f"[购买节点] 已发送购买成功消息: {purchase_message}")
    logger.debug(f"[购买节点] 消息长度: {len(purchase_message)} 字符")

    logger.info("[购买节点] 购买节点执行完成")

    return result
# 产品功能咨询节点
async def product_inquery_node(state: SellState) -> dict:
    logger.info("[产品咨询节点] 开始执行产品咨询节点")

    # 记录输入状态
    logger.debug(f"[产品咨询节点] 输入状态: {state}")

    # 对于功能咨询，我们需要触发工具调用
    last_message = state["messages"][-1]
    logger.debug(f"[产品查询节点] 最后一条消息: {last_message}")

    query = last_message.content if hasattr(last_message, 'content') else str(last_message)
    logger.info(f"[产品咨询节点] 提取查询内容，长度: {len(query)} 字符")
    logger.debug(f"[产品咨询节点] 查询内容: {query}")

    # 绑定工具到模型
    logger.debug("[产品咨询节点] 将search_production_knowledge工具绑定到模型")
    chat_model_with_tools = chat_model.bind_tools([search_production_knowledge], tool_choice="search_production_knowledge")

    # 调用模型
    logger.info("[产品咨询节点] 调用绑定工具的模型")
    response = await chat_model_with_tools.ainvoke([last_message])

    # 记录响应
    logger.debug(f"[产品咨询节点] 模型响应: {response}")
    logger.debug(f"[产品咨询节点] 响应类型: {type(response)}")

    result = {"messages":[response]}
    #logger.debug(f"[产品咨询节点] 返回结果消息数量: {len(result['messages'][-1].content)}")
    logger.info("[产品咨询节点] 产品咨询节点执行完成")

    return result
# 用户寻求与该产品的比较
async def comparsion_node(state:SellState)->dict:
    logger.info("产品比较节点[调用mcp服务]")

    chat_model_with_tools = chat_model.bind_tools([search_comparsion_procution],tool_choice="search_comparsion_procution") 
    response = await chat_model_with_tools.ainvoke(state["messages"])
    return {"messages":[response]}
async def comparsion_node_tool_after(state:SellState) -> dict:
    logger.info("[竞品工具执行后节点]")
    tool_content = state['messages'][-1].content
    messages = state['messages']
    messages = state['messages'][-7:-1]
    def messages_to_text(messages: List[AnyMessage]) -> str:
        """手动转换消息为文本（替代 format_to_openai）"""
        formatted = []
        for msg in messages:
            role_map = {
            "human": "user", "ai": "assistant", "system": "system", 
            "tool": "tool", "function": "function"
            }
            role = role_map.get(msg.type, msg.type)
            formatted.append({
                "role": role,
                "content": msg.content or ""
            })
        return json.dumps(formatted, ensure_ascii=False, indent=2)
    messages_text = messages_to_text(messages)
    prompt = SEARCH_SYNTHESIZE_PROMPT.format(
    search_results=tool_content,
    messages=messages_text
    )
    stream_writer = get_stream_writer()
    full_content = ""
    async for chunk in chat_model.astream([HumanMessage(content=prompt)]):
        full_content+=chunk.content
        stream_writer(chunk.content)
    ai_message = AIMessage(content = full_content)
    return {"messages":[ai_message]}

# 当消息列表过长，进行压缩
async def process_messages(state: SellState)->dict:
    logger.info("[消息处理节点] 开始执行消息处理节点")

    # 记录输入状态
    logger.debug(f"[消息处理节点] 输入状态: {state}")

    messages = state['messages']
    logger.debug(f"[消息处理节点] 当前消息数量: {len(messages)}")

    if len(messages) < state['messages_threshold']:
        logger.info("[消息处理节点] 消息数量未达到压缩阈值(20条)，无需压缩")
        return {}

    logger.info("[消息处理节点] 消息数量达到压缩阈值，开始压缩消息")

    try:
        from prompts import MESSAGE_SUMMARY_PROMPT
        system_message = messages[0]
        logger.debug(f"[消息处理节点] 系统消息: {system_message}")

        # 创建摘要提示词
        prompt_content = MESSAGE_SUMMARY_PROMPT.format(messages=messages[1:])
        logger.debug(f"[消息处理节点] 摘要提示词长度: {len(prompt_content)} 字符")

        # 调用模型生成摘要
        logger.info("[消息处理节点] 调用模型生成消息摘要")
        response = await chat_model.ainvoke([HumanMessage(content=prompt_content)])

        # 创建删除消息列表
        delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][1:]]
        logger.debug(f"[消息处理节点] 需要删除的消息数量: {len(delete_messages)}")

        # 添加新的摘要消息
        summary_message = AIMessage(content=response.content)
        delete_messages.append(summary_message)
        logger.debug(f"[消息处理节点] 添加摘要消息，内容长度: {len(response.content)} 字符")

        result = {"messages": delete_messages}
        logger.debug(f"[消息处理节点] 返回结果消息数量: {len(result['messages'])}")
        logger.info("[消息处理节点] 消息处理节点执行完成")

        return result
    except Exception as e:
        logger.error(f"[消息处理节点] 消息压缩过程中发生错误: {str(e)}", exc_info=True)
        logger.warning("[消息处理节点] 返回空结果，跳过消息压缩")
        return {}
