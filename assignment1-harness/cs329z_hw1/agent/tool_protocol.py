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
You have access to the following tools:

{tools_json}

Tool calling instructions:

1. Use tools when the user's request requires them.

2. To call a tool, use exactly this format:

<tool_call>
{{"name": "tool_name", "args": {{"parameter": "value"}}}}
</tool_call>

3. Use exact tool names and parameter names.

4. Follow the JSON Schema for argument types
   and required parameters.

5. Emit at most one tool call per response.

6. Use valid JSON.

7. After calling a tool, wait for its result.

8. If no tool is needed, answer normally
   without tool_call tags.

9. Never invent tool results.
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