import sys
import io
sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import asyncio
from graph import create_state_graph
from langgraph.types import Command
from state import SellState
from log_utils import AgentLogger
# 实例化全局 logger
logger = AgentLogger(log_file="./log/agent.log")

async def main():
    logger.info("[启动] 正在初始化智能销售 Agent")
    print("正在初始化智能销售 Agent ...,[注意：输入0即可退出该平台]")
    try:
        # 创建 graph（如果 create_state_graph 是 coroutine，要 await）
        logger.info("[初始化] 调用 create_state_graph()")
        graph = await create_state_graph()

        logger.info("[初始化] create_state_graph() 返回成功")
    except TypeError:
        # 如果 create_state_graph 是同步函数（谨慎处理）
        logger.warning("[初始化] create_state_graph() 看起来是同步函数，尝试直接调用")
        graph = create_state_graph()
        logger.info("[初始化] 同步 create_state_graph() 返回成功")
    except Exception as e:
        logger.error(f"[错误] create_state_graph 初始化失败: {e}")
        logger.error(traceback.format_exc())
        raise

    # 默认初始化 SellState
    default_state: SellState = {
        "try_count": 0,
        "threshold_refusal_count": 3,
        "user_input": "",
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
        "purchase_intent":False,
        "over":False,
        "messages_threshold":20,
    }
    
    logger.info(f"[状态初始化] default_state: try_count={default_state['try_count']} "
                f"threshold_refusal_count={default_state['threshold_refusal_count']} "
                f"threshold_token={default_state['threshold_token']}")
    config = {"configurable": {"thread_id": "abc123"}}
    logger.info(f"[配置] 使用 config: {config}")
    # 第一次启动 agent（初始调用）
    try:
        logger.info("[第一次启动] 调用 graph.astream 初始化对话")
        print("AI(客服):")
        async for chunk in  graph.astream(
            default_state,
            stream_mode="custom",
            config=config
        ):
            print(chunk, end="", flush=True)
        logger.info("[第一次启动] graph.astream 返回")
    except Exception as e:
        logger.error(f"[错误] graph.astream 初始化调用失败: {e}")
        logger.error(traceback.format_exc())
        raise
    # 对话循环
    try:
        cur_state=None
        while True:
            
            try:
                print()
                user_input = input("用户(客户端):")
            except UnicodeDecodeError:
                # 容错：如果终端编码异常，记录并用备用读取
                logger.warning("[输入] 捕获到 UnicodeDecodeError，尝试备用读取")
                user_input = input("用户(客户端):".encode("utf-8", "ignore").decode("utf-8"))
            logger.info(f"[用户输入] {user_input}")
            if user_input == "0":
                logger.info("[退出] 用户主动结束会话 (输入 0)")
                print(cur_state)
                print("会话已结束。")
                break
            try:
                logger.info("[resume] 调用 graph.ainvoke(Command(resume=...))")
                print("AI(客服):")
                ai_message = ""
                
                async for mode, chunk in graph.astream(Command(resume=user_input), stream_mode=["values", "custom"],config=config):
                    
                    if mode == "custom":
                        # 实时显示拒绝消息流
                        print(chunk, end="", flush=True)
                    elif mode == "values":
                        # 最终状态确认
                        cur_state=chunk
                        #print(chunk, end="", flush=True)
                print()
            #    print(cur_state)
                if cur_state['over']:
                    print(cur_state)
                    print("会话结束")
                    break
                logger.info("[resume] graph.stream 返回成功")
            except Exception as e:
                logger.error(f"[错误] graph.stream(resume) 调用失败: {e}")
                logger.error(traceback.format_exc())
                # 可选择继续或中断，这里继续循环以便用户重新输入
    except KeyboardInterrupt:
        logger.info("[中断] 捕获 KeyboardInterrupt，退出会话")
        print("\n会话被中断，已退出。")
    except Exception as e:
        logger.error(f"[主循环] 未捕获异常: {e}")
        logger.error(traceback.format_exc())
        print("发生未知错误，已记录日志。")
    finally:
        logger.info("[关闭] 会话结束，主程序退出")
        # 如果 AgentLogger 实现了 close/flush 方法，可以在这里调用
        if hasattr(logger, "close"):
            try:
                logger.close()
            except Exception:
                pass


if __name__ == "__main__":
    asyncio.run(main())
