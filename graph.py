from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from typing import Literal


from nodes import *
from state import SellState
from langgraph.prebuilt import ToolNode
def use_tools(state: SellState) -> Literal["tools","No"]:
    """路由函数"""
    last_message = state["messages"][-1]
    return "tools" if last_message.tool_calls else "No"
def soft_or_hard(state:SellState)->Literal["soft","hard"]:
    return "soft" if state["try_count"]<state['threshold_refusal_count'] else "hard"
async def create_state_graph() -> StateGraph:
    
    tool_node = ToolNode(
        tools=[search_production_knowledge]
    )
    
    search_tool_node = ToolNode(
            tools = [search_comparsion_procution]
            )
    builder = StateGraph(SellState)
    builder.add_node("greeting_node",greeting_node)                     # 开场
    builder.add_node("approval_node", approval_node)                    # 用户对话
    builder.add_node("judge_intention", judge_intention)                # 意图识别
    builder.add_node("intention_router",intention_router)               # 意图路由
    
    builder.add_node("chat_model_node",chat_model_node)
    builder.add_node("purchase_intent_node",purchase_intent_node)       #用户具有购买意图
    builder.add_node("product_inquery_node", product_inquery_node)      #咨询产品信息
    builder.add_node("purchase_node",purchase_node)                     # 用户确定购买
    builder.add_node("soft_rejection_node",soft_rejection_node)         # 软拒绝，可以进行劝说
    builder.add_node("hard_rejection_node",hard_rejection_node)         # 应拒绝，直接结束
    builder.add_node("process_messages",process_messages)               # 压缩上下文
    builder.add_node("tool_node", tool_node)                            # 工具调用
    builder.add_node("search_tool_node",search_tool_node)               # 搜索工具调用
    builder.add_node("unknown_node", unknown_node)                      # 兜底意图
    builder.add_node("comparsion_node",comparsion_node)
    builder.add_node("comparsion_node_tool_after",comparsion_node_tool_after)


    builder.add_edge(START, "greeting_node")
    builder.add_edge("greeting_node", "approval_node")
    builder.add_edge("approval_node", "judge_intention")
    builder.add_edge("judge_intention", "intention_router")
    
    builder.add_edge("chat_model_node","process_messages")
    builder.add_conditional_edges("soft_rejection_node",soft_or_hard,{"hard":"hard_rejection_node","soft":"chat_model_node"})
    builder.add_edge("hard_rejection_node","__end__")
    builder.add_edge("unknown_node","process_messages")
    builder.add_edge("purchase_intent_node","process_messages")
    builder.add_edge("purchase_node","__end__")
    
    builder.add_conditional_edges("product_inquery_node",use_tools,{"tools":"tool_node","No":"process_messages"})
    builder.add_conditional_edges("comparsion_node",use_tools,{"tools":"search_tool_node","No":"process_messages"})
    builder.add_edge("tool_node","process_messages")
    builder.add_edge("search_tool_node","comparsion_node_tool_after")
    builder.add_edge("comparsion_node_tool_after","process_messages")
    builder.add_edge("process_messages","approval_node") 
    graph = builder.compile(checkpointer=MemorySaver())
   # png_image = graph.get_graph().draw_mermaid_png()
    #with open("graph.png", "wb") as f:
     #   f.write(png_image)
    return graph
