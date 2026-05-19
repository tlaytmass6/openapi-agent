"""
OpenAPI Agent
--------------
Loads any OpenAPI spec, generates LLM tool definitions from it,
and lets you query the API in natural language.

Usage:
  python openapi_agent.py --spec petstore.yaml
  python openapi_agent.py --spec petstore.yaml --dry-run
  python openapi_agent.py --demo
"""

import yaml
import json
import argparse
import requests
from groq import Groq

# ── Colours ───────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


# ── Step 1: Parse OpenAPI spec into tool definitions ──────────────────────────

def parse_spec(spec: dict) -> list[dict]:
    """
    Extract all endpoints from an OpenAPI spec and convert them
    into LLM tool definitions (name, description, parameters).
    """
    tools = []
    base_url = ""

    # Get base URL if available
    if "servers" in spec:
        base_url = spec["servers"][0].get("url", "")

    paths = spec.get("paths", {})

    for path, methods in paths.items():
        for method, details in methods.items():
            if method not in ("get", "post", "put", "delete", "patch"):
                continue

            # Build a clean function name from method + path
            # e.g. GET /pets/{id} -> get_pets_id
            name = f"{method}_{path.replace('/', '_').replace('{', '').replace('}', '').strip('_')}"
            name = name.replace("-", "_").replace("__", "_").lower()

            description = details.get("summary") or details.get("description") or f"{method.upper()} {path}"

            # Build parameters schema
            properties = {}
            required = []

            # Path and query parameters
            for param in details.get("parameters", []):
                pname = param["name"]
                pschema = param.get("schema", {"type": "string"})
                pdesc = param.get("description", "")
                properties[pname] = {
                    "type": pschema.get("type", "string"),
                    "description": pdesc
                }
                if param.get("required", False):
                    required.append(pname)

            # Request body
            body = details.get("requestBody", {})
            if body:
                content = body.get("content", {})
                json_body = content.get("application/json", {})
                body_schema = json_body.get("schema", {})
                body_props = body_schema.get("properties", {})
                for bname, bschema in body_props.items():
                    properties[bname] = {
                        "type": bschema.get("type", "string"),
                        "description": bschema.get("description", "")
                    }
                if body.get("required"):
                    required += body_schema.get("required", [])

            tools.append({
                "name": name,
                "description": description,
                "method": method.upper(),
                "path": path,
                "base_url": base_url,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            })

    return tools


def tools_for_llm(tools: list[dict]) -> list[dict]:
    """Convert parsed tools into the format Groq/OpenAI expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"]
            }
        }
        for t in tools
    ]


# ── Step 2: Execute a tool call ───────────────────────────────────────────────

def execute_tool(tool_name: str, arguments: dict, tools: list[dict], dry_run: bool) -> str:
    """
    Find the matching tool and either execute the HTTP call
    or return a dry-run description.
    """
    tool = next((t for t in tools if t["name"] == tool_name), None)
    if not tool:
        return f"Tool '{tool_name}' not found."

    method = tool["method"]
    path = tool["path"]
    base_url = tool["base_url"]

    # Fill path parameters
    url = base_url + path
    path_params = {}
    query_params = {}
    body = {}

    for key, value in arguments.items():
        if f"{{{key}}}" in url:
            url = url.replace(f"{{{key}}}", str(value))
            path_params[key] = value
        elif method in ("POST", "PUT", "PATCH"):
            body[key] = value
        else:
            query_params[key] = value

    if dry_run:
        lines = [
            f"{YELLOW}[DRY RUN]{RESET} Would execute:",
            f"  {BOLD}{method}{RESET} {url}",
        ]
        if query_params:
            lines.append(f"  Query params: {json.dumps(query_params)}")
        if body:
            lines.append(f"  Body: {json.dumps(body)}")
        return "\n".join(lines)

    # Real HTTP call
    try:
        resp = requests.request(
            method, url,
            params=query_params,
            json=body if body else None,
            timeout=5
        )
        return f"Status {resp.status_code}: {resp.text[:500]}"
    except Exception as e:
        return f"Request failed: {e}"


# ── Step 3: LLM reasoning loop ────────────────────────────────────────────────

def agent_loop(user_input: str, tools: list[dict], dry_run: bool) -> None:
    client = Groq()
    llm_tools = tools_for_llm(tools)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an API assistant. Use the available tools to answer the user's request. "
                "Always explain what you are doing before calling a tool. "
                "After getting a result, summarise it clearly for the user."
            )
        },
        {"role": "user", "content": user_input}
    ]

    print(f"\n{BOLD}{BLUE}Agent:{RESET} ", end="", flush=True)

    # Agentic loop — keep going until no more tool calls
    while True:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            max_tokens=1024,
            messages=messages,
            tools=llm_tools,
            tool_choice="auto"
        )

        msg = response.choices[0].message

        # Print any text the model produced
        if msg.content:
            print(msg.content)

        # No tool calls — we are done
        if not msg.tool_calls:
            break

        # Process each tool call
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls})

        for call in msg.tool_calls:
            fn_name = call.function.name
            fn_args = json.loads(call.function.arguments)

            print(f"\n{CYAN}[Calling tool]{RESET} {fn_name}({json.dumps(fn_args)})")
            result = execute_tool(fn_name, fn_args, tools, dry_run)
            print(result)

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result
            })

        print(f"\n{BOLD}{BLUE}Agent:{RESET} ", end="", flush=True)


# ── Demo spec (Petstore subset, no external file needed) ─────────────────────

DEMO_SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "Pet Store", "version": "1.0.0"},
    "servers": [{"url": "https://petstore3.swagger.io/api/v3"}],
    "paths": {
        "/pet/findByStatus": {
            "get": {
                "summary": "Find pets by status",
                "parameters": [
                    {
                        "name": "status",
                        "in": "query",
                        "required": True,
                        "schema": {"type": "string"},
                        "description": "Status of the pet: available, pending, or sold"
                    }
                ]
            }
        },
        "/pet/{petId}": {
            "get": {
                "summary": "Find pet by ID",
                "parameters": [
                    {
                        "name": "petId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "integer"},
                        "description": "ID of the pet to retrieve"
                    }
                ]
            },
            "delete": {
                "summary": "Delete a pet by ID",
                "parameters": [
                    {
                        "name": "petId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "integer"},
                        "description": "ID of the pet to delete"
                    }
                ]
            }
        },
        "/store/inventory": {
            "get": {
                "summary": "Get store inventory — returns pet counts by status",
                "parameters": []
            }
        }
    }
}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="OpenAPI Agent")
    parser.add_argument("--spec",    help="Path to OpenAPI YAML or JSON file")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be called without making real HTTP requests")
    parser.add_argument("--demo",    action="store_true",
                        help="Run with a built-in Petstore spec")
    args = parser.parse_args()

    if args.demo:
        spec = DEMO_SPEC
    elif args.spec:
        with open(args.spec) as f:
            spec = yaml.safe_load(f) if args.spec.endswith((".yaml", ".yml")) else json.load(f)
    else:
        parser.print_help()
        return

    tools = parse_spec(spec)
    mode = f"{YELLOW}DRY RUN{RESET}" if args.dry_run else f"{GREEN}LIVE{RESET}"

    print(f"\n{BOLD}{BLUE}━━━ OPENAPI AGENT ━━━{RESET}  mode: {mode}")
    print(f"Loaded {BOLD}{len(tools)}{RESET} endpoints:\n")
    for t in tools:
        print(f"  {CYAN}{t['method']:<8}{RESET} {t['path']:<35} {t['description']}")

    print(f"\n{YELLOW}Type your request in plain English. Type 'exit' to quit.{RESET}\n")

    while True:
        try:
            user_input = input(f"{BOLD}You:{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Bye!")
            break
        agent_loop(user_input, tools, dry_run=args.dry_run)
        print()


if __name__ == "__main__":
    main()