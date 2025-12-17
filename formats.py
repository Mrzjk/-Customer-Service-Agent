from pydantic import BaseModel,Field

from constant import UserIntent
class UserIntentFormat(BaseModel):
    intent: UserIntent = Field(..., description="用户意图类别")
if __name__=="__main__":
    print(UserIntentFormat.model_json_schema())
