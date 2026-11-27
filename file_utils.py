from config import FILE_CONTEXT
from config import FILE_CONTEXT2
from pathlib import Path

def make_file_prompt(path: str, task: str) -> str:
    with Path(path).expanduser().open("r", encoding="utf-8") as file:
        content = file.read()

    return FILE_CONTEXT.format(
        task=task,
        content=content
    )

def make_write_prompt(task: str):
    return FILE_CONTEXT2.format(
        task=task
    )
   
def write_in_file(path: str | Path, content: str) -> None:
    with Path(path).expanduser().open("w", encoding="utf-8") as file:
        file.write(content)
