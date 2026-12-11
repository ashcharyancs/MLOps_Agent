
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import WorkflowRequest, ApprovalRequest
from app.workflow import run_workflow


app = FastAPI(
    title="MLOps Agent Suite",
    description="AI-assisted MLOps workflow automation platform",
    version="0.1.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Temporary in-memory storage for MVP.
workflow_runs = {}


@app.get("/")
def home():

    return {
        "message": "MLOps Agent Suite API is running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.post("/workflow/run")
def execute_workflow(request: WorkflowRequest):

    try:

        result = run_workflow(request.workflow_name)

        report = result["report"]

        # Apply user-configured monitoring thresholds
        # to the resulting incident classification.
        threshold_incidents = []

        if (
            result["drift_result"]["max_drift_score"]
            > request.drift_threshold
        ):
            threshold_incidents.append("DATA_DRIFT")

        if (
            result["incoming_f1"]
            < request.performance_threshold
        ):
            threshold_incidents.append(
                "MODEL_PERFORMANCE_DEGRADATION"
            )

        if threshold_incidents:

            result["incident"]["status"] = "OPEN"
            result["incident"]["severity"] = "HIGH"
            result["incident"]["issues"] = threshold_incidents

            result["recommendation"] = {
                "action": "RETRAIN_MODEL",
                "reason": "Configured monitoring threshold violated.",
                "requires_approval": True
            }

            result["approval_status"] = "PENDING"

        else:

            result["incident"] = {
                "status": "NONE",
                "severity": "LOW",
                "issues": []
            }

            result["recommendation"] = {
                "action": "NO_ACTION",
                "reason": "No configured threshold was violated.",
                "requires_approval": False
            }

            result["approval_status"] = "NOT_REQUIRED"

        report.update({
            "incident": result["incident"],
            "recommendation": result["recommendation"],
            "approval_status": result["approval_status"]
        })

        run_id = result["run_id"]

        workflow_runs[run_id] = {
            "report": report,
            "approval_status": result["approval_status"]
        }

        return {
            "success": True,
            "run_id": run_id,
            "report": report
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.get("/workflow/runs")
def get_workflow_runs():

    return workflow_runs


@app.get("/workflow/{run_id}")
def get_workflow_report(run_id: str):

    if run_id not in workflow_runs:

        raise HTTPException(
            status_code=404,
            detail="Workflow run not found"
        )

    return workflow_runs[run_id]


@app.post("/workflow/approve")
def approve_action(request: ApprovalRequest):

    if request.run_id not in workflow_runs:

        raise HTTPException(
            status_code=404,
            detail="Workflow run not found"
        )

    run = workflow_runs[request.run_id]

    if run["approval_status"] != "PENDING":

        raise HTTPException(
            status_code=400,
            detail="This workflow does not have a pending approval"
        )

    status = "APPROVED" if request.approved else "REJECTED"

    run["approval_status"] = status
    run["report"]["approval_status"] = status

    run["report"]["approval"] = {
        "status": status,
        "comments": request.comments
    }

    return {
        "success": True,
        "run_id": request.run_id,
        "approval_status": status
    }
