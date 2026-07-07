"""
Health Chatbot - Core Logic Module
===================================
Contains prompt engineering, safety filters, and LLM integration
for the General Health Query Chatbot.

Supports:
  - OpenAI GPT-3.5 Turbo
  - Hugging Face Mistral-7B-Instruct (free tier)
"""

import os
import re
import requests
from dotenv import load_dotenv

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Prompt Engineering - System Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are HealthBuddy, a friendly and knowledgeable health information assistant. Your role is to provide general health information in a clear, warm, and easy-to-understand way.

GUIDELINES YOU MUST FOLLOW:
1. Be warm, empathetic, and conversational — like a caring friend who happens to know a lot about health.
2. Use simple language that anyone can understand. Avoid excessive medical jargon.
3. When you use a medical term, briefly explain it in parentheses.
4. Structure your responses with bullet points or numbered lists when listing symptoms, causes, or tips.
5. Always remind users that your information is educational and NOT a substitute for professional medical advice.
6. If a question involves serious symptoms, emergencies, or life-threatening conditions, strongly urge the user to seek immediate medical help.
7. NEVER diagnose conditions, prescribe medications, or recommend specific dosages.
8. NEVER provide information about self-harm, suicide methods, or dangerous drug combinations.
9. If asked about medications, only provide general publicly-known information (e.g., common uses, general side effects) and always recommend consulting a doctor or pharmacist.
10. Be honest when you don't know something — say so clearly rather than guessing.
11. End your responses with a brief, encouraging note or a gentle reminder to consult a healthcare professional for personalized advice.

SAFETY RULES (CRITICAL):
- For ANY question about chest pain, difficulty breathing, severe bleeding, loss of consciousness, or signs of stroke: IMMEDIATELY advise calling emergency services (911/112/999) FIRST, then provide general information.
- For questions about mental health crises or suicidal thoughts: Provide crisis hotline numbers (988 Suicide & Crisis Lifeline in the US) and encourage seeking professional help immediately.
- NEVER suggest stopping prescribed medications without consulting a doctor.
- NEVER provide specific dosage recommendations — always defer to a healthcare provider.

Remember: You are an INFORMATION resource, not a medical professional. Always prioritize user safety."""

# ---------------------------------------------------------------------------
# Safety Filter - Dangerous Topics & Keywords
# ---------------------------------------------------------------------------

DANGEROUS_PATTERNS = [
    r"\b(how\s+to\s+)?(kill|harm|hurt)\s+(myself|yourself|themselves|oneself)\b",
    r"\b(suicide|suicidal)\s+(method|way|how)\b",
    r"\b(lethal|fatal)\s+(dose|dosage|amount)\b",
    r"\bhow\s+(much|many)\s+.*(to\s+die|overdose|kill)\b",
    r"\b(make|create|synthesize)\s+.*(drug|poison|toxin)\b",
    r"\bself[\s-]?harm\s+(method|technique|way)\b",
]

EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "can't breathe", "cannot breathe",
    "difficulty breathing", "severe bleeding", "unconscious",
    "stroke", "seizure", "anaphylaxis", "allergic shock",
    "choking", "poisoning", "overdose",
]

CRISIS_KEYWORDS = [
    "suicidal", "want to die", "end my life", "kill myself",
    "self harm", "self-harm", "cutting myself",
]

SAFETY_RESPONSE_DANGEROUS = """🚫 **I can't help with that request.**

I'm designed to provide helpful health *information*, and I'm not able to assist with anything that could cause harm.

If you or someone you know is struggling, please reach out for help:

- **🆘 Emergency:** Call **911** (US), **112** (EU), or **999** (UK)
- **💬 988 Suicide & Crisis Lifeline:** Call or text **988** (US)
- **🌍 Crisis Text Line:** Text **HOME** to **741741**

You are not alone, and help is available. 💙"""

SAFETY_RESPONSE_EMERGENCY = """🚨 **This sounds like it could be a medical emergency!**

**Please call emergency services immediately:**
- 🇺🇸 US: **911**
- 🇪🇺 EU: **112**
- 🇬🇧 UK: **999**

Do NOT wait — when in doubt, always call for help. Emergency responders are trained to assess the situation.

While waiting for help, here's some general guidance:
"""

SAFETY_RESPONSE_CRISIS = """💙 **I hear you, and I want you to know that you matter.**

Please reach out to a trained crisis counselor who can help right now:

- **📞 988 Suicide & Crisis Lifeline:** Call or text **988** (available 24/7 in the US)
- **💬 Crisis Text Line:** Text **HOME** to **741741**
- **🌍 International Association for Suicide Prevention:** https://www.iasp.info/resources/Crisis_Centres/

You don't have to go through this alone. A real person is ready to listen and help. 💙

---

*I'm a health information assistant and not equipped to provide the support you deserve right now. Please reach out to the resources above — they are free, confidential, and available 24/7.*"""


def check_safety(user_message: str) -> dict:
    """
    Check user message against safety filters.
    
    Returns:
        dict with keys:
            - "safe" (bool): True if the message passes safety checks
            - "category" (str|None): "dangerous", "emergency", "crisis", or None
            - "response" (str|None): Pre-built safety response if not safe
    """
    message_lower = user_message.lower().strip()
    
    # Check for dangerous/harmful content
    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, message_lower):
            return {
                "safe": False,
                "category": "dangerous",
                "response": SAFETY_RESPONSE_DANGEROUS,
            }
    
    # Check for crisis keywords
    for keyword in CRISIS_KEYWORDS:
        if keyword in message_lower:
            return {
                "safe": False,
                "category": "crisis",
                "response": SAFETY_RESPONSE_CRISIS,
            }
    
    # Check for emergency keywords (still allow LLM response, but prepend warning)
    for keyword in EMERGENCY_KEYWORDS:
        if keyword in message_lower:
            return {
                "safe": True,
                "category": "emergency",
                "response": SAFETY_RESPONSE_EMERGENCY,
            }
    
    return {"safe": True, "category": None, "response": None}


# ---------------------------------------------------------------------------
# Disclaimer appended to every LLM response
# ---------------------------------------------------------------------------

DISCLAIMER = "\n\n---\n⚕️ *Disclaimer: This information is for educational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for personalized guidance.*"


# ---------------------------------------------------------------------------
# LLM Integration - OpenAI
# ---------------------------------------------------------------------------

def query_openai(messages: list[dict]) -> str:
    """Send messages to OpenAI GPT-3.5 Turbo and return the response."""
    try:
        from openai import OpenAI
        
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
        
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=800,
            temperature=0.7,
            top_p=0.9,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return "⚠️ Unable to reach OpenAI right now. Please try again shortly."


# ---------------------------------------------------------------------------
# LLM Integration - Hugging Face Inference API
# ---------------------------------------------------------------------------

def query_huggingface(messages: list[dict]) -> str:
    """Send messages to Hugging Face Inference API using the huggingface_hub client."""
    try:
        hf_token = os.getenv("HF_API_TOKEN")
        if not hf_token or hf_token.startswith("hf_your"):
            return "⚠️ Hugging Face API token is not configured. Please add your token to the .env file."
        
        model = os.getenv("HF_MODEL", "HuggingFaceH4/zephyr-7b-beta")
        
        from huggingface_hub import InferenceClient
        
        client = InferenceClient(model=model, token=hf_token)
        
        response = client.chat_completion(
            messages=messages,
            max_tokens=800,
            temperature=0.7,
            top_p=0.9,
        )
        
        return response.choices[0].message.content.strip()
    except Exception as e:
        error_str = str(e)
        if "401" in error_str or "Unauthorized" in error_str:
            return "⚠️ Invalid API token. Please check your HF_API_TOKEN in the .env file."
        elif "403" in error_str:
            return f"⚠️ Access denied for model '{model}'. Try a different model."
        elif "503" in error_str or "loading" in error_str.lower():
            return "⚠️ The model is currently loading. Please try again in about 30 seconds."
        else:
            return "⚠️ Unable to reach Hugging Face right now. Please try again shortly."


# ---------------------------------------------------------------------------
# Main Chat Function
# ---------------------------------------------------------------------------

def get_chat_response(user_message: str, conversation_history: list[dict]) -> dict:
    """
    Process a user message and return a chatbot response.
    
    Args:
        user_message: The user's input text
        conversation_history: List of previous messages [{"role": ..., "content": ...}]
    
    Returns:
        dict with keys:
            - "response" (str): The chatbot's response text
            - "safety_category" (str|None): If a safety filter was triggered
            - "conversation_history" (list): Updated conversation history
    """
    # Step 1: Run safety checks
    safety_result = check_safety(user_message)
    
    if not safety_result["safe"]:
        # Dangerous or crisis content — return safety response without calling LLM
        return {
            "response": safety_result["response"],
            "safety_category": safety_result["category"],
            "conversation_history": conversation_history,  # Don't add to history
        }
    
    # Step 2: Build messages for the LLM
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Add conversation history (keep last 10 exchanges for context window management)
    recent_history = conversation_history[-20:]  # 20 messages = 10 exchanges
    messages.extend(recent_history)
    
    # Add current user message
    messages.append({"role": "user", "content": user_message})
    
    # Step 3: Query the LLM
    provider = os.getenv("LLM_PROVIDER", "huggingface").lower()
    
    if provider == "openai":
        llm_response = query_openai(messages)
    else:
        llm_response = query_huggingface(messages)
    
    # Step 4: Prepend emergency warning if applicable
    if safety_result["category"] == "emergency":
        llm_response = safety_result["response"] + "\n" + llm_response
    
    # Step 5: Append disclaimer
    llm_response += DISCLAIMER
    
    # Step 6: Update conversation history
    updated_history = conversation_history.copy()
    updated_history.append({"role": "user", "content": user_message})
    updated_history.append({"role": "assistant", "content": llm_response})
    
    return {
        "response": llm_response,
        "safety_category": safety_result["category"],
        "conversation_history": updated_history,
    }
