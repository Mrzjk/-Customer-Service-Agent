from typing import TypedDict, Annotated, List, Dict
from langgraph.graph.message import AnyMessage
from langgraph.graph.message import add_messages
class SellState(TypedDict):
    try_count: int
    threshold_refusal_count: int
    user_input: str
    messages: Annotated[List[AnyMessage], add_messages]  # ✅ 修正 Annotated
    total_token: int
    threshold_token: int
    over: bool
    messages_threshold:int
    
    user_intent: int
    need_detected: bool
    conversation_summary: str
    
    stage: str
    product_info: Dict[str, str]
    user_profile: Dict[str, str]
    last_bot_action: str
    purchase_intent: bool
