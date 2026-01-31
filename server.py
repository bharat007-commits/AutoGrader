# server.py
from fastmcp import FastMCP
from grader import grade_response

mcp = FastMCP(name="auto-grader-mcp")


# -----------------------------
# TOOL: grading
# -----------------------------
@mcp.tool()
def grade(
    question: str,
    references: str,
    student_answer: str
) -> dict:
    """
    Grade a student's answer using a transformer model with LLM fallback.
    """
    return grade_response(
        question=question,
        references=references,
        student_answer=student_answer
    )

# -----------------------------
# RESOURCE: metadata
# -----------------------------
@mcp.resource("mcp://grader/metadata")
def grader_metadata() -> dict:
    """
    Static model metadata computed during offline evaluation.
    """
    return {
        "model_name": "DistilBERT (Phase-1 transformer baseline)",
        "model_accuracy": 0.47,
        "model_macro_f1": 0.31,
        "confidence_threshold": 0.6,
        "labels": [
            "correct",
            "correct_but_incomplete",
            "contradictory",
            "incorrect"
        ]
    }



if __name__ == "__main__":
    mcp.run()
    # mcp.run()
