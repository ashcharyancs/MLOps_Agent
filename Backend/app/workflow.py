
from typing import TypedDict, Any
from datetime import datetime
import uuid

from langgraph.graph import StateGraph, START, END

from app.ml_pipeline import (
    generate_data,
    validate_data,
    train_model
)

from app.monitoring import (
    generate_incoming_data,
    detect_drift,
    evaluate_incoming_data
)


class WorkflowState(TypedDict, total=False):

    run_id: str
    workflow_name: str

    reference_data: Any
    incoming_data: Any

    model: Any
    metrics: dict

    drift_result: dict
    incoming_f1: float

    incident: dict
    investigation: dict
    recommendation: dict

    approval_status: str
    report: dict

    error: str


def generate_dataset(state: WorkflowState):

    print("Generating training data...")

    df = generate_data(5000)

    return {
        "reference_data": df,
        "run_id": str(uuid.uuid4())
    }


def validate_dataset(state: WorkflowState):

    print("Validating dataset...")

    validate_data(state["reference_data"])

    return {}


def train_baseline_model(state: WorkflowState):

    print("Training baseline model...")

    model, metrics, X_test, y_test = train_model(
        state["reference_data"]
    )

    return {
        "model": model,
        "metrics": metrics
    }


def evaluate_model(state: WorkflowState):

    print("Evaluating baseline model...")

    metrics = state["metrics"]

    return {
        "metrics": metrics
    }


def monitor_model(state: WorkflowState):

    print("Monitoring incoming data...")

    incoming_data = generate_incoming_data(1000)

    drift_result = detect_drift(
        state["reference_data"],
        incoming_data
    )

    incoming_f1 = evaluate_incoming_data(
        state["model"],
        incoming_data
    )

    return {
        "incoming_data": incoming_data,
        "drift_result": drift_result,
        "incoming_f1": incoming_f1
    }


def investigate_incident(state: WorkflowState):

    print("Investigating incident...")

    drift = state["drift_result"]
    incoming_f1 = state["incoming_f1"]

    incidents = []

    if drift["drift_detected"]:
        incidents.append("DATA_DRIFT")

    if incoming_f1 < 0.70:
        incidents.append("MODEL_PERFORMANCE_DEGRADATION")

    if incidents:

        investigation = {
            "status": "INVESTIGATED",
            "detected_issues": incidents,
            "evidence": {
                "max_drift_score": drift["max_drift_score"],
                "incoming_f1": incoming_f1,
                "baseline_f1": state["metrics"]["f1_score"]
            },
            "possible_cause": (
                "Incoming customer data distribution changed. "
                "Model performance requires review."
            )
        }

        incident = {
            "status": "OPEN",
            "severity": "HIGH",
            "issues": incidents
        }

    else:

        investigation = {
            "status": "NO_ISSUE",
            "detected_issues": [],
            "possible_cause": "No threshold violation detected."
        }

        incident = {
            "status": "NONE",
            "severity": "LOW",
            "issues": []
        }

    return {
        "incident": incident,
        "investigation": investigation
    }


def recommend_action(state: WorkflowState):

    print("Generating recommendations...")

    if state["incident"]["status"] == "OPEN":

        recommendation = {
            "action": "RETRAIN_MODEL",
            "reason": (
                "Data drift or model performance degradation "
                "was detected."
            ),
            "requires_approval": True
        }

        approval_status = "PENDING"

    else:

        recommendation = {
            "action": "NO_ACTION",
            "reason": "No incident detected.",
            "requires_approval": False
        }

        approval_status = "NOT_REQUIRED"

    return {
        "recommendation": recommendation,
        "approval_status": approval_status
    }


def human_approval(state: WorkflowState):

    print("Checking human approval requirement...")

    # This MVP does not automatically execute remediation.
    # The API will collect the human decision separately.

    return {}


def generate_report(state: WorkflowState):

    print("Generating final report...")

    report = {
        "run_id": state["run_id"],
        "workflow_name": state.get(
            "workflow_name",
            "Churn Monitoring MVP"
        ),
        "created_at": datetime.now().isoformat(),
        "baseline_metrics": state["metrics"],
        "incoming_f1": state["incoming_f1"],
        "drift": state["drift_result"],
        "incident": state["incident"],
        "investigation": state["investigation"],
        "recommendation": state["recommendation"],
        "approval_status": state["approval_status"]
    }

    return {
        "report": report
    }


def build_workflow():

    graph = StateGraph(WorkflowState)

    graph.add_node("generate_data", generate_dataset)
    graph.add_node("validate_data", validate_dataset)
    graph.add_node("train_model", train_baseline_model)
    graph.add_node("evaluate_model", evaluate_model)
    graph.add_node("monitor_model", monitor_model)
    graph.add_node("investigate", investigate_incident)
    graph.add_node("recommend", recommend_action)
    graph.add_node("approval", human_approval)
    graph.add_node("report", generate_report)

    graph.add_edge(START, "generate_data")
    graph.add_edge("generate_data", "validate_data")
    graph.add_edge("validate_data", "train_model")
    graph.add_edge("train_model", "evaluate_model")
    graph.add_edge("evaluate_model", "monitor_model")
    graph.add_edge("monitor_model", "investigate")
    graph.add_edge("investigate", "recommend")
    graph.add_edge("recommend", "approval")
    graph.add_edge("approval", "report")
    graph.add_edge("report", END)

    return graph.compile()


workflow = build_workflow()


def run_workflow(workflow_name="Churn Monitoring MVP"):

    initial_state = {
        "workflow_name": workflow_name
    }

    result = workflow.invoke(initial_state)

    return result
