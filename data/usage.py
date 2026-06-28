from typing import Optional, Dict, Any
from pydantic import BaseModel, Field

class ModelUsage(BaseModel):
    """LLM model usage metrics."""
    model: str = Field(..., description="Name of the LLM model used")
    prompt_tokens: int = Field(..., description="Number of tokens in the prompt")
    completion_tokens: int = Field(..., description="Number of tokens in the completion")
    total_tokens: int = Field(..., description="Total number of tokens used")
    prompt_tokens_details: Dict[str, Any] = Field(default_factory=dict, description="Detailed breakdown of prompt tokens")
    completion_tokens_details: Dict[str, Any] = Field(default_factory=dict, description="Detailed breakdown of completion tokens")
    session_id: Optional[str] = Field(None, description="Associated session ID")
    question_id: Optional[str] = Field(None, description="Associated question ID")
    task_name: Optional[str] = Field(None, description="Name of the task that triggered this LLM call")