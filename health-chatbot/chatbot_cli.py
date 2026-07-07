"""
HealthBuddy — CLI Chat Mode
============================
A standalone command-line version of the health chatbot.
Run this script directly for a terminal-based conversation.

Usage:
    python chatbot_cli.py
"""

from chatbot import get_chat_response
import os

# ANSI color codes for terminal styling
class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    PURPLE = "\033[35m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    BLUE = "\033[34m"


def print_banner():
    """Print the startup banner."""
    print(f"\n{Colors.PURPLE}{Colors.BOLD}")
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║     🏥  HealthBuddy — Health Chat Assistant  ║")
    print("  ╚══════════════════════════════════════════════╝")
    print(f"{Colors.RESET}")
    
    provider = os.getenv("LLM_PROVIDER", "huggingface")
    print(f"  {Colors.DIM}Provider: {provider}{Colors.RESET}")
    print(f"  {Colors.DIM}Type 'quit' or 'exit' to end the conversation{Colors.RESET}")
    print(f"  {Colors.DIM}Type 'clear' to reset conversation history{Colors.RESET}")
    print()
    
    print(f"  {Colors.CYAN}Hello! I'm HealthBuddy 👋{Colors.RESET}")
    print(f"  {Colors.DIM}I can help with general health questions.{Colors.RESET}")
    print(f"  {Colors.DIM}Remember: I provide information, not medical advice!{Colors.RESET}")
    print()


def main():
    """Run the CLI chatbot loop."""
    print_banner()
    
    conversation_history = []
    
    while True:
        try:
            # Get user input
            user_input = input(f"  {Colors.GREEN}{Colors.BOLD}You:{Colors.RESET} ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ("quit", "exit", "bye", "q"):
                print(f"\n  {Colors.PURPLE}Take care! Remember to consult a healthcare")
                print(f"  professional for any health concerns. 💙{Colors.RESET}\n")
                break
            
            if user_input.lower() == "clear":
                conversation_history = []
                print(f"  {Colors.DIM}✓ Conversation history cleared.{Colors.RESET}\n")
                continue
            
            # Get response
            print(f"\n  {Colors.CYAN}{Colors.BOLD}HealthBuddy:{Colors.RESET} ", end="")
            print(f"{Colors.DIM}thinking...{Colors.RESET}", end="\r")
            
            result = get_chat_response(user_input, conversation_history)
            conversation_history = result["conversation_history"]
            
            # Format and print response
            response = result["response"]
            
            # Add color based on safety category
            if result["safety_category"] == "dangerous":
                color = Colors.RED
            elif result["safety_category"] == "crisis":
                color = Colors.YELLOW
            elif result["safety_category"] == "emergency":
                color = Colors.YELLOW
            else:
                color = Colors.CYAN
            
            # Clear the "thinking..." line and print response
            print(f"  {color}{Colors.BOLD}HealthBuddy:{Colors.RESET}")
            
            # Indent response lines for better readability
            for line in response.split("\n"):
                print(f"  {color}{line}{Colors.RESET}")
            
            print()  # blank line between exchanges
            
        except KeyboardInterrupt:
            print(f"\n\n  {Colors.PURPLE}Goodbye! Stay healthy! 💙{Colors.RESET}\n")
            break
        except EOFError:
            break


if __name__ == "__main__":
    main()
