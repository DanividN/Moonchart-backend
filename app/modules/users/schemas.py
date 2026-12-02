from uuid import UUID
from pydantic import BaseModel, ConfigDict, EmailStr, Field

# Token schemas
class Token(BaseModel):
    access_token: str
    token_type: str

class TokenPayload(BaseModel):
    sub: str | None = None

# User schemas
class UserBase(BaseModel):
    email: EmailStr
    is_active: bool = True
    role: str = "user"

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

class UserResponse(UserBase):
    id: UUID

    model_config = ConfigDict(from_attributes=True)
