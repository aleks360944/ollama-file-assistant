import ollama
from config import MAX_HISTORY_MESSAGES, MODEL, SYSTEM_PROMPT

chat_history = [{"role": "system", "content": SYSTEM_PROMPT}]


def ask_model(user_message: str):
    global chat_history

    chat_history.append(
        {
            "role": "user",
            "content": user_message
        }
    )

    full_ai_response = ""
    try:
        response_stream = ollama.chat(model=MODEL, messages=chat_history, stream=True)
        print("AI: ", end="", flush=True)
        for chunk in response_stream:
            piece = chunk["message"]["content"]
            full_ai_response += piece
            print(piece, end="", flush=True)
        print()
    except (ollama.ResponseError, ConnectionError, OSError) as exc:
        chat_history.pop()
        print(f"[Ошибка Ollama]: {exc}. Проверьте, что Ollama запущена и модель {MODEL} установлена.")
        return ""

    chat_history.append({"role": "assistant", "content": full_ai_response})
    del chat_history[1:-MAX_HISTORY_MESSAGES]
    
    return full_ai_response

def generate_file_data(prompt: str, *, show_output: bool = True) -> str:

    full_ai_response = ""
    try:
        response_stream = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], stream=True)
        if show_output:
            print("AI (Файл): ", end="", flush=True)
        for chunk in response_stream:
            piece = chunk["message"]["content"]
            full_ai_response += piece
            if show_output:
                print(piece, end="", flush=True)
        if show_output:
            print()
    except (ollama.ResponseError, ConnectionError, OSError) as exc:
        raise RuntimeError(f"Не удалось получить ответ от Ollama: {exc}. Проверьте запуск Ollama и наличие модели {MODEL}.") from exc
    
    return full_ai_response
