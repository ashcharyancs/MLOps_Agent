
from pydantic import BaseModel
from typing import Optional


class WorkflowRequest(BaseModel):
    workflow_name: str = "Churn Monitoring MVP"
    drift_threshold: float = 0.5
    performance_threshold: float = 0.70


class ApprovalRequest(BaseModel):
    run_id: str
    approved: bool
    comments: Optional[str] = None
