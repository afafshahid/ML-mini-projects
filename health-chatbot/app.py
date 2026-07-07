"""
Health Chatbot - Flask Web Application
=======================================
A General Health Query Chatbot with a beautiful web UI.
Uses prompt engineering and safety filters to provide
friendly, clear, and safe health information.
"""

from flask import Flask, render_template, request, jsonify, session
from chatbot import get_chat_response
import os
import secrets

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", secrets.token_hex(32))


@app.route("/")
def index():
    """Serve the main chatbot UI."""
    session["conversation_history"] = []
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """Handle chat messages from the frontend."""
    data = request.get_json()
    user_message = data.get("message", "").strip()
    
    if not user_message:
        return jsonify({"error": "Empty message"}), 400
    
    # Retrieve conversation history from session
    conversation_history = session.get("conversation_history", [])
    
    # Get chatbot response
    result = get_chat_response(user_message, conversation_history)
    
    # Update session history
    session["conversation_history"] = result["conversation_history"]
    
    return jsonify({
        "response": result["response"],
        "safety_category": result["safety_category"],
    })


@app.route("/api/clear", methods=["POST"])
def clear_history():
    """Clear the conversation history."""
    session["conversation_history"] = []
    return jsonify({"status": "cleared"})


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    provider = os.getenv("LLM_PROVIDER", "huggingface")
    return jsonify({
        "status": "ok",
        "provider": provider,
    })


# ---------------------------------------------------------------------------
# Example queries endpoint (for the UI suggestion chips)
# ---------------------------------------------------------------------------
EXAMPLE_QUERIES = [
    {"text": "What causes a sore throat?", "icon": "🤒"},
    {"text": "Is paracetamol safe for children?", "icon": "💊"},
    {"text": "How can I improve my sleep quality?", "icon": "😴"},
    {"text": "What are the symptoms of dehydration?", "icon": "💧"},
    {"text": "How do I manage seasonal allergies?", "icon": "🌸"},
    {"text": "What foods boost the immune system?", "icon": "🥦"},
]


@app.route("/api/examples", methods=["GET"])
def get_examples():
    """Return example queries for the UI."""
    return jsonify({"examples": EXAMPLE_QUERIES})


if __name__ == "__main__":
    import sys
    import io
    
    # Force UTF-8 output on Windows to support emoji
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    
    print("\n" + "=" * 60)
    print("  [+] HealthBuddy Chatbot - Starting Up...")
    print("=" * 60)
    
    provider = os.getenv("LLM_PROVIDER", "huggingface")
    print(f"  LLM Provider: {provider}")
    
    if provider == "openai":
        key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
        print(f"  Model: {model}")
        print(f"  API Key: {'configured' if key and not key.startswith('sk-your') else 'NOT SET'}")
    else:
        token = os.getenv("HF_API_TOKEN", "")
        model = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
        print(f"  Model: {model}")
        print(f"  API Token: {'configured' if token and not token.startswith('hf_your') else 'NOT SET'}")
    
    print(f"\n  Open http://127.0.0.1:5000 in your browser")
    print("=" * 60 + "\n")
    
    debug_mode = os.getenv("FLASK_DEBUG", "").lower() in {"1", "true", "yes", "on"}
    app.run(debug=debug_mode, host="127.0.0.1", port=5000)
