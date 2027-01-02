from jsonschema import Draft202012Validator

from cs329z_hw1.types import ToolSpec, ToolResult


class ToolRegistry:

    def __init__(self, tools: list[ToolSpec]):

        self.tools = {
            tool.name: tool
            for tool in tools
        }


    def get_tool(self, name: str) -> ToolSpec | None:
        return self.tools.get(name)

    
    def schemas(self) -> list[dict]:

        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }
            for tool in self.tools.values()
        ]

    def validate(
        self,
        name: str,
        args: dict
    ) -> ToolResult | None:

        tool = self.tools.get(name)

        if tool is None:

            return ToolResult(
                status="unknown_tool",
                content=f"Unknown tool: {name}"
            )

        try:

            validator = Draft202012Validator(
                tool.parameters
            )

            validator.validate(args)

        except Exception as e:

            return ToolResult(
                status="invalid_args",
                content=str(e)
            )

        return None

    def execute(
        self,
        name: str,
        args: dict
    ) -> ToolResult:

        error = self.validate(name, args)

        if error is not None:
            return error

        tool = self.tools[name]

        try:

            result = tool.fn(**args)

            return ToolResult(
                status="ok",
                content=str(result)
            )

        except Exception as e:

            return ToolResult(
                status="tool_error",
                content=str(e)
            )