# 🏥 HealthBuddy — General Health Query Chatbot

A prompt-engineering-based chatbot that answers general health questions using LLMs (Large Language Models). Features a beautiful web UI, robust safety filters, and support for multiple LLM providers.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Flask](https://img.shields.io/badge/Flask-3.x-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ Features

- **🤖 Dual LLM Support** — OpenAI GPT-3.5 Turbo or Hugging Face Mistral-7B-Instruct (free tier)
- **🎨 Beautiful Dark UI** — Premium glassmorphism design with micro-animations
- **🛡️ Safety Filters** — Multi-layered safety checks for dangerous, emergency, and crisis content
- **💬 Prompt Engineering** — Carefully crafted system prompts for friendly, accurate health information
- **📱 Responsive Design** — Works beautifully on desktop and mobile
- **🔄 Conversation Memory** — Maintains context across the conversation

## 🚀 Quick Start

### 1. Clone & Install Dependencies

```bash
cd health_chatbot
pip install -r requirements.txt
```

### 2. Configure API Keys

Copy the example environment file and add your API key:

```bash
cp .env.example .env
```

Edit `.env` and choose your provider:

#### Option A: Hugging Face (Free)
1. Get a free API token at https://huggingface.co/settings/tokens
2. Set in `.env`:
   ```
   LLM_PROVIDER=huggingface
   HF_API_TOKEN=hf_your-token-here
   ```

#### Option B: OpenAI
1. Get an API key at https://platform.openai.com/api-keys
2. Set in `.env`:
   ```
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-your-key-here
   ```

### 3. Run the Application

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## 📁 Project Structure

```
health_chatbot/
├── app.py                  # Flask web application & API routes
├── chatbot.py              # Core chatbot logic, prompt engineering & safety filters
├── chatbot_cli.py          # Standalone CLI version (no web server needed)
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── templates/
│   └── index.html          # Main chatbot HTML template
└── static/
    ├── css/
    │   └── style.css       # Premium dark theme stylesheet
    └── js/
        └── app.js          # Frontend chat logic & markdown renderer
```

## 🛡️ Safety Architecture

The chatbot implements a **three-tier safety system**:

| Level | Trigger | Response |
|-------|---------|----------|
| 🚫 **Dangerous** | Self-harm, lethal dosage queries | Blocks LLM, shows crisis resources |
| 🚨 **Emergency** | Chest pain, stroke symptoms, etc. | Prepends emergency warning, then LLM responds |
| 💙 **Crisis** | Suicidal ideation keywords | Blocks LLM, shows crisis hotlines |

Additionally, the **system prompt** instructs the LLM to:
- Never diagnose conditions
- Never prescribe medications or dosages
- Always recommend consulting a healthcare professional
- Append a medical disclaimer to every response

## 🎯 Prompt Engineering

The system prompt is designed to make the LLM act as **"HealthBuddy"** — a warm, knowledgeable health information assistant. Key design decisions:

1. **Persona** — Friendly, empathetic, like a caring friend with health knowledge
2. **Language** — Simple, jargon-free; explains medical terms in parentheses
3. **Structure** — Uses bullet points and numbered lists for readability
4. **Boundaries** — Clear rules about what NOT to do (diagnose, prescribe, etc.)
5. **Safety** — Critical safety rules for emergencies and mental health crises

## 💡 Example Queries

- "What causes a sore throat?"
- "Is paracetamol safe for children?"
- "How can I improve my sleep quality?"
- "What are the symptoms of dehydration?"
- "How do I manage seasonal allergies?"
- "What foods boost the immune system?"

## 🖥️ CLI Mode

For a simple terminal-based experience without the web UI:

```bash
python chatbot_cli.py
```

## 📝 License

MIT License — feel free to use and modify for your projects.
