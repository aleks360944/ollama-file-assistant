from commands import COMMANDS, change_directory
from llm import ask_model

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

        if user_message == "/q" or user_message == "q":
            break

        elif user_message == "/cd" or user_message.startswith("/cd "):
            change_directory(user_message[3:].strip())
        elif user_message == "/model" or user_message.startswith("/model "):
            COMMANDS["/model"](user_message[6:].strip())
        elif user_message in COMMANDS:
            COMMANDS[user_message]()

        else:
            ask_model(user_message)


if __name__ == "__main__":
    main()
