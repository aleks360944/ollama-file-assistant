from config import EMOJI_MAP, PROJECT_ROOT
from llm import generate_file_data 
from file_utils import make_file_prompt, make_write_prompt, write_in_file
from pathlib import Path
import seedir as sd

def read_file_command():
    path = input("Path: ")

    task = input("Task: ")

    try:
        prompt = make_file_prompt(path, task)
        generate_file_data(prompt)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[Ошибка]: Не удалось прочитать файл или получить ответ: {exc}")

def write_file_command():
    path = input("Path: ")

    task = input("Task: ")
            
    prompt = make_write_prompt(task)
            
    target = Path(path).expanduser()
    if target.exists():
        answer = input(f"Файл {target} уже существует и будет перезаписан. Продолжить? [y/N]: ").strip().lower()
        if answer not in {"y", "yes", "д", "да"}:
            print("Запись отменена.")
            return

    try:
        content = generate_file_data(prompt, show_output=False)
        write_in_file(target, content)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[Ошибка]: Не удалось создать файл: {exc}")
        return
    print(f"[Система]: Файл успешно записан по пути {target}")

def working_directory():
    print(Path.cwd())

def file_list():
    for item in Path('.').iterdir():
        if item.is_dir():
            icon = '📁'
        elif item.is_file():

            icon = EMOJI_MAP.get(item.suffix.lower(), '📄')
        else:
            icon = '⚙️'

        print(f"{icon} {item.name}")

def draw_tree():
    sd.seedir(PROJECT_ROOT, exclude_folders=['__pycache__', '.git', '.venv', 'venv'])

def help_command():
    print("""/readfile - Читать файл
/writeinfile - Записать в файл
/pwd - Посмотреть рабочую папку
/listdir - Посмотреть список файлов
/tree - Посмотреть древо файлов
/help - Список команд
/q - Выйти
""")


COMMANDS = {
    "/readfile": read_file_command,
    "/writeinfile": write_file_command,
    "/help": help_command,
    "/pwd": working_directory,
    "/listdir": file_list,
    "/tree": draw_tree
}
