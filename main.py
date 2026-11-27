from llm import ask_model
from commands import COMMANDS

def main():
    while True:
        print()
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение работы.")
            break

        if not user_message:
            continue

        if user_message == "/q":
            break

        elif user_message in COMMANDS:
            COMMANDS[user_message]()
            
        else:
            ask_model(user_message)


if __name__ == "__main__":
    main()
