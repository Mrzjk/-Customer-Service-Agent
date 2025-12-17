from enum import Enum, auto

class UserIntent(Enum):
    # ====== 会话基础 ======
    GREETING = auto()              # 打招呼 / 在吗
    SMALL_TALK = auto()            # 闲聊 / 模糊表达 / 无关内容
    UNKNOWN = auto()               # 无法识别意图

    # ====== 售前咨询 ======
    INQUIRY_FEATURE = auto()       # 咨询产品功能
    INQUIRY_PRICE = auto()         # 询问价格 / 套餐
    DEMO_REQUEST = auto()          # 请求演示 / 试用
    COMPARISON = auto()            # 对比竞品 / 犹豫型提问

    # ====== 转化阶段 ======
    PURCHASE_INTENT = auto()       # 有购买意向（但未确认）
    PURCHASE_CONFIRM = auto()      # 明确要买 / 怎么下单

    # ====== 售后与反馈 ======
    SUPPORT_REQUEST = auto()       # 技术支持 / 使用问题
    FEEDBACK = auto()              # 建议 / 吐槽 / 评价

    # ====== 拒绝与流失 ======
    SOFT_REJECTION = auto()        # 暂时不需要 / 先看看
    HARD_REJECTION = auto()        # 明确拒绝 / 不要再联系

 
