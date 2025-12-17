import gradio as gr
import asyncio
import threading
import queue
import time
import sys
import io
from typing import Generator, List, Tuple

# 重定向标准输入输出以支持中文
sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from graph import create_state_graph
from langgraph.types import Command
from state import SellState
from log_utils import AgentLogger

# 创建全局变量
graph = None
config = {"configurable": {"thread_id": "abc123"}}
logger = AgentLogger(log_file="./logs/agent.log")

# 自定义CSS样式，模仿GPT风格
custom_css = """
.container {
    max-width: 800px !important;
    margin: 0 auto !important;
}
.chatbot-container {
    height: 600px;
    overflow-y: auto;
}
.user-message {
    background-color: #f7f7f8;
    border-radius: 8px;
    padding: 10px 15px;
    margin: 10px 0;
    text-align: left;
}
.bot-message {
    background-color: #ffffff;
    border-radius: 8px;
    padding: 10px 15px;
    margin: 10px 0;
    text-align: left;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
.send-btn {
    background-color: #10a37f !important;
    color: white !important;
    border: none !important;
    padding: 10px 20px !important;
    border-radius: 6px !important;
    cursor: pointer !important;
}
.send-btn:hover {
    background-color: #0d8a6a !important;
}
"""

async def initialize_graph():
    """初始化图"""
    global graph
    try:
        graph = await create_state_graph()
        print("图初始化成功")
    except Exception as e:
        print(f"图初始化失败: {e}")
        raise

async def get_ai_response(user_input: str) -> str:
    """获取AI响应"""
    global graph, config
    
    if graph is None:
        await initialize_graph()
    
    try:
        # 创建默认状态
        default_state: SellState = {
            "try_count": 0,
            "threshold_refusal_count": 3,
            "user_input": user_input,
            "messages": [],
            "total_token": 0,
            "threshold_token": 5000,
            "user_intent": 0,
            "need_detected": False,
            "conversation_summary": "",
            "stage": "",
            "product_info": {},
            "user_profile": {},
            "last_bot_action": "",
        }
        
        # 如果是第一条消息，先进行问候
        if not hasattr(get_ai_response, 'first_message_sent'):
            setattr(get_ai_response, 'first_message_sent', True)
            response_text = ""
            async for chunk in graph.astream(
                default_state,
                stream_mode="custom",
                config=config
            ):
                response_text += chunk
            return response_text
        else:
            # 后续消息处理
            response_text = ""
            async for chunk in graph.astream(
                Command(resume=user_input),
                stream_mode="custom",
                config=config
            ):
                response_text += chunk
            return response_text
    except Exception as e:
        logger.error(f"获取AI响应时出错: {e}")
        return "抱歉，我在处理您的请求时遇到了问题，请稍后再试。"

def respond(message: str, history: List[Tuple[str, str]]) -> Generator:
    """响应用户消息"""
    # 添加用户消息到历史
    history.append((message, None))
    yield history
    
    # 获取AI响应
    try:
        # 在新事件循环中运行异步函数
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        response = loop.run_until_complete(get_ai_response(message))
        loop.close()
        
        # 模拟打字效果显示响应
        displayed_response = ""
        for char in response:
            displayed_response += char
            history[-1] = (message, displayed_response)
            yield history
            # 控制打字速度
            time.sleep(0.02)
    except Exception as e:
        error_msg = f"处理消息时出错: {str(e)}"
        history[-1] = (message, error_msg)
        yield history

def launch_interface():
    """启动Gradio界面"""
    with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 妙界智能销售助手")
        gr.Markdown("与我们的AI健康顾问进行对话，获取关于按摩椅产品的专业建议。")
        
        chatbot = gr.Chatbot(
            label="对话窗口",
            bubble_full_width=False,
            avatar_images=(
                "https://cdn-icons-png.flaticon.com/512/4712/4712035.png",  # 用户头像
                "https://cdn-icons-png.flaticon.com/512/4712/4712139.png"   # 机器人头像
            ),
            elem_classes=["chatbot-container"]
        )
        
        msg = gr.Textbox(
            label="输入消息",
            placeholder="请输入您的问题...",
            container=False
        )
        
        clear = gr.Button("清除对话", variant="secondary")
        
        msg.submit(respond, [msg, chatbot], [chatbot], queue=False)
        msg.submit(lambda: "", None, [msg], queue=False)
        
        clear.click(lambda: [], None, chatbot, queue=False)
    
    # 初始化图
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(initialize_graph())
        loop.close()
        print("AI代理初始化完成")
    except Exception as e:
        print(f"AI代理初始化失败: {e}")
    
    demo.launch(server_name="0.0.0.0", server_port=7860)

if __name__ == "__main__":
    launch_interface()