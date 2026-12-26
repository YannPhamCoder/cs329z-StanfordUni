from pathlib import Path
from uuid import uuid4

from cs329z_hw1 import sandbox
from cs329z_hw1.tokens import count_tokens


def truncate_output(
    text: str,
    max_tokens: int
) -> str:

    if count_tokens(text) <= max_tokens:
        return text

    marker = "\n... output truncated ...\n"

    head_size = len(text) // 2
    tail_size = len(text) - head_size

    while True:

        head = text[:head_size]

        tail = text[-tail_size:] if tail_size else ""

        shown = head + marker + tail

        if count_tokens(shown) <= max_tokens:
            return shown

        if head_size == 0 and tail_size == 0:
            return ""

        head_size //= 2
        tail_size //= 2


def format_terminal_result(result) -> str:

    parts = [
        f"Exit code: {result.exit_code}",
        f"stdout:\n{result.stdout}",
        f"stderr:\n{result.stderr}"
    ]

    if result.rejected:
        parts.insert(
            0,
            f"Command rejected: {result.reason}"
        )

    if result.timed_out:
        parts.insert(
            0,
            "Command timed out."
        )

    return "\n\n".join(parts)


def run_terminal_tool(
    cmd: str,
    config
) -> str:

    result = sandbox.run_terminal(
        cmd,
        workspace=config.workspace,
        timeout=config.terminal_timeout
    )

    # 根据上下文预算限制单次工具输出
    observation_budget = min(
        1000,
        max(1, config.context_budget // 4)
    )

    shown = format_terminal_result(result)

    if count_tokens(shown) > observation_budget:

        # 保存完整输出
        workspace = Path(config.workspace)

        filename = (
            f"terminal_output_{uuid4().hex}.txt"
        )

        output_path = workspace / filename

        output_path.write_text(
            shown,
            encoding="utf-8"
        )

        # 保留执行状态和文件路径
        header = (
            f"Exit code: {result.exit_code}\n"
            f"Full output saved to: {filename}\n"
        )

        if result.rejected:
            header += (
                f"Command rejected: {result.reason}\n"
            )

        if result.timed_out:
            header += "Command timed out.\n"

        header += "stdout/stderr preview:\n"

        remaining_budget = max(
            1,
            observation_budget
            - count_tokens(header)
            - 10
        )

        preview = truncate_output(
            shown,
            remaining_budget
        )

        shown = header + preview

    # 失败时由 ToolRegistry 转换为 tool_error
    if (
        result.rejected
        or result.timed_out
        or result.exit_code != 0
    ):
        raise RuntimeError(shown)

    return shown