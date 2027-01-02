import json

from cs329z_hw1.types import (
    ToolCall,
    ParsedResponse
)


START_TAG = "<tool_call>"
END_TAG = "</tool_call>"


def render_tools(schemas: list[dict]) -> str:

    tools_json = json.dumps(
        schemas,
        ensure_ascii=False,
        indent=2
    )

    return f"""
Available tools:

{tools_json}

To invoke a tool, return one JSON object
enclosed by the following delimiters:

{START_TAG}
{{"name":"tool_name","args":{{"parameter":"value"}}}}
{END_TAG}

Use the actual tool name and arguments
from the available schemas.

Emit at most one tool call per response.
The harness executes the call and returns its result.

If no tool is needed, answer normally.
Never invent tool results.
"""


def format_tool_call(
    text: str,
    call: ToolCall
) -> str:

    payload = {
        "name": call.name,
        "args": call.args
    }

    encoded = json.dumps(
        payload,
        ensure_ascii=False
    )

    return (
        f"{text}\n"
        f"{START_TAG}\n"
        f"{encoded}\n"
        f"{END_TAG}"
    ).strip()


def parse_response(text: str) -> ParsedResponse:

    start = text.find(START_TAG)

    # 1. No tool call
    if start == -1:

        return ParsedResponse(
            text=text.strip(),
            tool_call=None,
            error=None
        )

    # 2. Extract everything after the opening tag
    remaining = text[
        start + len(START_TAG):
    ].lstrip()

    try:

        # 3. Parse exactly one JSON value
        decoder = json.JSONDecoder()

        payload, end = decoder.raw_decode(
            remaining
        )

        # 4. Check the closing tag
        tail = remaining[end:].lstrip()

        if not tail.startswith(END_TAG):

            raise ValueError(
                "Missing closing tool_call tag"
            )

        # 5. Extract text after the tool call
        after = tail[len(END_TAG):]

        # 6. Reject multiple tool calls
        if START_TAG in after:

            raise ValueError(
                "Multiple tool calls are not allowed"
            )

        # 7. Validate the payload structure
        if not isinstance(payload, dict):

            raise ValueError(
                "Tool call must be a JSON object"
            )

        name = payload.get("name")
        args = payload.get("args")

        if not isinstance(name, str) or not name:

            raise ValueError(
                "Invalid tool name"
            )

        if not isinstance(args, dict):

            raise ValueError(
                "Tool arguments must be an object"
            )

        # 8. Remove the tool call from the reply
        clean_text = (
            text[:start] + after
        ).strip()

        return ParsedResponse(
            text=clean_text,
            tool_call=ToolCall(
                name=name,
                args=args
            ),
            error=None
        )

    except Exception as e:

        return ParsedResponse(
            text=text.strip(),
            tool_call=None,
            error=str(e)
        )