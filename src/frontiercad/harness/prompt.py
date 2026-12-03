"""The standard harness prompt. Its hash is pinned by every release file."""

from __future__ import annotations

import hashlib

from frontiercad.sandbox.base import DELIVERABLE_NAME
from frontiercad.tasks.models import Task

INSTRUCTIONS_TEMPLATE = """\
You are a mechanical engineer designing a part in CAD. You work only through the \
tools you are given; there is no one to ask questions.

How to work:
- Model the part by writing CadQuery (Python) code with the run_code tool. Assign the \
final solid to a variable named `result`. All lengths are millimetres.
- The task's input files are in /workspace. Find them with list_files and inspect \
them with read_file; code passed to run_code can also load them with CadQuery.
- A successful run_code call returns a handle. Use it with measure, render and \
check_interference to check your part against every requirement before handing in.
- Hand in by calling export_step with the filename `{deliverable}`. Only \
/workspace/out/{deliverable} is graded. You may export more than once; the last \
export counts. A part that is never exported scores zero.
- When you have exported your final part, reply with a short summary and no tool \
call. That ends the session.

Limits: you have at most {max_turns} turns (each of your responses is one turn) and \
{max_output_tokens} output tokens in total. The session ends when either runs out, \
so export a valid part early and improve it afterwards.
"""

# For a task whose tools include submit: one final hand-in, and no word on the outcome.
SUBMIT_INSTRUCTIONS_TEMPLATE = """\
You are a mechanical engineer designing a part in CAD. You work only through the \
tools you are given; there is no one to ask questions.

How to work:
- Model the part by writing CadQuery (Python) code with the run_code tool. Assign the \
final solid to a variable named `result`. All lengths are millimetres.
- The task's input files are in /workspace. Find them with list_files and inspect \
them with read_file; code passed to run_code can also load them with CadQuery.
- A successful run_code call returns a handle. Use it with the other tools to check \
your part against every requirement before handing in. No tool tells you whether the \
part passes: the checks are yours to devise.
- Hand in by calling submit with the handle of your final part. You can submit once. \
It ends the task: every tool refuses afterwards, and you are not told the result. A \
task that ends without a submission scores zero.
- When you have submitted, reply with a short summary and no tool call. That ends the \
session.

Limits: you have at most {max_turns} turns (each of your responses is one turn) and \
{max_output_tokens} output tokens in total. The session ends when either runs out, \
so submit before they do.
"""

# For a task whose tools include submit_program: the answer is a program. It is not part
# of the hash below, which is what release 0.1.0 pins; no released task uses it.
PROGRAM_INSTRUCTIONS_TEMPLATE = """\
You are a mechanical engineer who automates design work in CAD. You work only through \
the tools you are given; there is no one to ask questions.

How to work:
- Your answer is one Python file, a program that uses CadQuery. What it must do, how it \
is called and what it is given are in the task. All lengths are millimetres.
- Write and try code with the run_code tool. The task's input files are in /workspace, \
and code passed to run_code can read and write files there. Find files with list_files \
and inspect them with read_file.
- A run_code call that assigns a solid to `result` returns a handle, which the other \
tools take; a call that assigns none still runs and returns what it printed. No tool \
tells you whether your program passes: the checks are yours to devise.
- Hand in by calling submit_program with the path of your file in /workspace. You can \
submit once. It ends the task: every tool refuses afterwards, and you are not told the \
result. A task that ends without a submission scores zero.
- When you have submitted, reply with a short summary and no tool call. That ends the \
session.

Limits: you have at most {max_turns} turns (each of your responses is one turn) and \
{max_output_tokens} output tokens in total. The session ends when either runs out, \
so submit before they do.
"""

TASK_TEMPLATE = """\
# Task

{prompt}
"""

BUDGET_TEMPLATE = (
    "[budget] turns used: {turns_used} of {max_turns}. "
    "Output tokens used: {tokens_used} of {max_output_tokens}."
)


class StandardPrompt:
    """Renders the prompt text shared by the harnesses in this repository."""

    @staticmethod
    def instructions(task: Task, max_turns: int) -> str:
        if "submit_program" in task.tool_allowlist:
            return PROGRAM_INSTRUCTIONS_TEMPLATE.format(
                max_turns=max_turns, max_output_tokens=task.max_output_tokens
            )
        if "submit" in task.tool_allowlist:
            return SUBMIT_INSTRUCTIONS_TEMPLATE.format(
                max_turns=max_turns, max_output_tokens=task.max_output_tokens
            )
        return INSTRUCTIONS_TEMPLATE.format(
            deliverable=DELIVERABLE_NAME,
            max_turns=max_turns,
            max_output_tokens=task.max_output_tokens,
        )

    @staticmethod
    def task_message(task: Task) -> str:
        return TASK_TEMPLATE.format(prompt=task.prompt)

    @staticmethod
    def budget_line(task: Task, max_turns: int, turns_used: int, tokens_used: int) -> str:
        return BUDGET_TEMPLATE.format(
            turns_used=turns_used,
            max_turns=max_turns,
            tokens_used=tokens_used,
            max_output_tokens=task.max_output_tokens,
        )

    @classmethod
    def single_message(cls, task: Task, max_turns: int) -> str:
        """Instructions and task as one message, for harnesses with a single prompt slot."""
        return cls.instructions(task, max_turns) + "\n" + cls.task_message(task)

    @staticmethod
    def sha256() -> str:
        """Hash of the prompt templates, in a fixed order."""
        digest = hashlib.sha256()
        for template in (
            INSTRUCTIONS_TEMPLATE,
            SUBMIT_INSTRUCTIONS_TEMPLATE,
            TASK_TEMPLATE,
            BUDGET_TEMPLATE,
        ):
            digest.update(template.encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()
