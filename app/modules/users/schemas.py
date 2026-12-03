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

class EmailRequest(BaseModel):
    email: EmailStr


class LinkToken(BaseModel):
    token: str = Field(min_length=32, max_length=128)


class ResetPassword(LinkToken):
    password: str = Field(min_length=8, max_length=128)


class ChangePassword(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=8, max_length=128)


class UserResponse(UserBase):
    email_verified: bool
    id: UUID

    model_config = ConfigDict(from_attributes=True)
