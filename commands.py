from pathlib import Path

import seedir as sd

from config import AVAILABLE_MODELS, CLOUD_MODELS, EMOJI_MAP, FREE_CLOUD_MODELS, LOCAL_MODELS, PROJECT_ROOT

WORKING_DIRECTORY = Path.cwd().resolve()


def change_directory(argument: str = "") -> None:
    global WORKING_DIRECTORY
    raw_path = argument.strip().strip('"').strip("'")
    if not raw_path:
        print(f"Текущая рабочая папка: {WORKING_DIRECTORY}")
        return
    target = Path(raw_path).expanduser()
    if not target.is_absolute():
        target = WORKING_DIRECTORY / target
    try:
        target = target.resolve(strict=True)
    except OSError as exc:
        print(f"[Ошибка]: Не удалось открыть папку: {exc}")
        return
    if not target.is_dir():
        print("[Ошибка]: Указанный путь не является папкой.")
        return
    WORKING_DIRECTORY = target
    print(f"Рабочая папка: {WORKING_DIRECTORY}")


def working_directory():
    print(WORKING_DIRECTORY)


def file_list():
    try:
        for item in sorted(WORKING_DIRECTORY.iterdir(), key=lambda path: (not path.is_dir(), path.name.lower())):
            icon = "📁" if item.is_dir() else EMOJI_MAP.get(item.suffix.lower(), "📄")
            print(f"{icon} {item.name}")
    except OSError as exc:
        print(f"[Ошибка]: Не удалось прочитать папку: {exc}")


def draw_tree():
    sd.seedir(PROJECT_ROOT, exclude_folders=["__pycache__", ".git", ".venv", "venv"])


def help_command():
    print("""Команды:
/cd [путь] - Выбрать рабочую папку (путь можно заключить в кавычки)
/pwd - Показать рабочую папку
/listdir - Показать её содержимое
/tree - Показать дерево файлов проекта
/model [имя] - Показать или выбрать локальную или облачную модель
/help - Показать эту справку
/q - Выйти

Чтобы попросить ассистента прочитать или изменить файл, напишите обычный запрос.
""")


def select_model(argument: str = "") -> None:
    from llm import set_model

    if not argument:
        current = set_model()
        print("Локальные модели:")
        for model, description in LOCAL_MODELS.items():
            marker = " (выбрана)" if model == current else ""
            print(f"- {model} — {description}{marker}")
        print("\nБесплатный облачный вариант (нужен API-ключ OpenRouter):")
        for model, description in FREE_CLOUD_MODELS.items():
            marker = " (выбрана)" if model == current else ""
            print(f"- {model} — {description}{marker}")
        print("\nOllama Cloud (запросы уходят в облако, могут требоваться кредиты):")
        for model, description in CLOUD_MODELS.items():
            marker = " (выбрана)" if model == current else ""
            print(f"- {model} — {description}{marker}")
        print("\nИспользование: /model openrouter/free")
        return

    model = argument.strip().lower()
    if model == "qwen2.5-coder:7":
        model = "qwen2.5-coder:7b"
    if model not in AVAILABLE_MODELS:
        print(f"Неизвестная модель: {model}. Выполните /model, чтобы увидеть список.")
        return
    set_model(model)
    if model in FREE_CLOUD_MODELS:
        print(f"Выбрана бесплатная облачная модель: {model}.")
        print("Создайте API-ключ OpenRouter и задайте переменную OPENROUTER_API_KEY перед запуском приложения.")
        print("Запросы отправляются OpenRouter и выбранному им поставщику модели; действуют лимиты бесплатного доступа.")
    elif model in CLOUD_MODELS:
        print(f"Выбрана облачная модель: {model}. Войдите в Ollama командой `ollama signin`.")
        print("Текст сообщений и переданные модели файлы уйдут в облако Ollama; могут требоваться кредиты или план.")
    else:
        print(f"Выбрана модель: {model}. Если она ещё не загружена, выполните: ollama pull {model}")


def resolve_file_reference(reference: str) -> Path:
    """Resolve an LLM-selected file and reject paths outside the working directory."""
    candidate = Path(reference).expanduser()
    if not candidate.is_absolute():
        candidate = WORKING_DIRECTORY / candidate
    resolved = candidate.resolve(strict=True)
    if not resolved.is_file() or not resolved.is_relative_to(WORKING_DIRECTORY):
        raise ValueError("Разрешены только файлы внутри выбранной рабочей папки.")
    return resolved


COMMANDS = {
    "/help": help_command,
    "/model": select_model,
    "/pwd": working_directory,
    "/listdir": file_list,
    "/tree": draw_tree,
}
