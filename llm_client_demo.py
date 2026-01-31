"""
llm_client_demo.py

Demonstrates integration of an external LLM client with the MCP grading server.
The LLM acts as an orchestrator and decides to invoke MCP tools.
The grading decision is made entirely by the MCP grading pipeline.
"""

import json
import subprocess
import sys
import argparse
import requests

# =============================
# LLM CLIENT (GROQ)
# =============================
from dotenv import load_dotenv
import os

load_dotenv()
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def call_mcp(requests_payload):
    process = subprocess.Popen(
        [sys.executable, "server.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )

    stdout, _ = process.communicate(
        "\n".join(json.dumps(r) for r in requests_payload)
    )

    responses = []
    for line in stdout.splitlines():
        try:
            responses.append(json.loads(line))
        except Exception:
            pass

    return responses


# =============================
# MCP RESOURCE: METADATA
# =============================
def get_model_metadata():
    responses = call_mcp(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2023-10-07",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "llm-client",
                        "version": "1.0",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "resources/read",
                "params": {
                    "uri": "mcp://grader/metadata",
                },
            },
        ]
    )

    resource = next(r for r in responses if r["id"] == 2)
    return json.loads(resource["result"]["contents"][0]["text"])


# =============================
# MCP TOOL: GRADE
# =============================
def grade_via_mcp(question, reference, student_answer):
    responses = call_mcp(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2023-10-07",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "llm-client",
                        "version": "1.0",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "grade",
                    "arguments": {
                        "question": question,
                        "references": reference,
                        "student_answer": student_answer,
                    },
                },
            },
        ]
    )

    tool = next(r for r in responses if r["id"] == 2)
    result = tool.get("result", {})

    # FastMCP typically returns data in 'content' list
    if "content" in result:
        for item in result["content"]:
            if item.get("type") == "text":
                # Some versions return a stringified JSON dict
                try:
                    return json.loads(item["text"])
                except:
                    return item["text"]
    # Case 1: structuredContent already provided (BEST)
    if "structuredContent" in result:
        return result["structuredContent"]
    
    # Case 2: direct dict return (MOST COMMON on FastMCP)
    if isinstance(result, dict) and "label" in result:
        return result
    raise RuntimeError(f"MCP returned no usable content: {tool}")
    # return tool["result"]["structuredContent"]


# =============================
# ENTRY POINT (DYNAMIC INPUT)
# =============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLM client demo for MCP grading server"
    )

    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--reference", type=str, default="")
    parser.add_argument("--student_answer", type=str, required=True)

    args = parser.parse_args()

    metadata = get_model_metadata()
    print("\nMODEL METADATA:")
    print(metadata)

    #  grading
    result = grade_via_mcp(
        args.question, args.reference, args.student_answer
    )
    print("\n GRADING RESULT:")
    print(result)

