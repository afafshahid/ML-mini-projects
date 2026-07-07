/**
 * VitaBot — Frontend Chat Logic
 * ===============================
 * Handles chat interactions, message rendering, and UI state.
 */

// ---------- DOM Elements ----------
const chatArea = document.getElementById('chat-area');
const welcomeScreen = document.getElementById('welcome-screen');
const messageInput = document.getElementById('message-input');
const sendBtn = document.getElementById('send-btn');
const clearBtn = document.getElementById('clear-btn');
const typingIndicator = document.getElementById('typing-indicator');
const exampleChipsContainer = document.getElementById('example-chips');
const disclaimerBanner = document.getElementById('disclaimer-banner');
const dismissDisclaimer = document.getElementById('dismiss-disclaimer');
const emergencyFab = document.getElementById('emergency-fab');

// ---------- State ----------
let isLoading = false;

// ---------- Initialization ----------
document.addEventListener('DOMContentLoaded', () => {
    loadExampleChips();
    messageInput.focus();
});

// ---------- Event Listeners ----------
sendBtn.addEventListener('click', sendMessage);

messageInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

clearBtn.addEventListener('click', clearChat);

dismissDisclaimer.addEventListener('click', () => {
    disclaimerBanner.classList.add('hidden');
});

emergencyFab.addEventListener('click', () => {
    alert(
        '🚨 EMERGENCY CONTACTS\n\n' +
        '🇵🇰 PAKISTAN:\n' +
        '   • Rescue: 1122\n' +
        '   • Edhi Ambulance: 115\n' +
        '   • Aman Ambulance: 1021\n' +
        '   • Police: 15\n' +
        '   • Fire Brigade: 16\n\n' +
        '🇺🇸 USA: 911\n' +
        '🇬🇧 UK: 999\n' +
        '🇪🇺 EU: 112\n\n' +
        'If this is a medical emergency, please call immediately!'
    );
});

// ---------- Load Example Chips ----------
async function loadExampleChips() {
    try {
        const res = await fetch('/api/examples');
        const data = await res.json();
        
        exampleChipsContainer.innerHTML = '';
        data.examples.forEach(example => {
            const chip = document.createElement('button');
            chip.className = 'example-chip';
            chip.innerHTML = `<span class="chip-icon">${example.icon}</span>${example.text}`;
            chip.addEventListener('click', () => {
                messageInput.value = example.text;
                sendMessage();
            });
            exampleChipsContainer.appendChild(chip);
        });
    } catch (err) {
        console.error('Failed to load examples:', err);
    }
}

// ---------- Send Message ----------
async function sendMessage() {
    const text = messageInput.value.trim();
    if (!text || isLoading) return;
    
    // Hide welcome screen
    if (welcomeScreen) {
        welcomeScreen.style.display = 'none';
    }
    
    // Add user message
    appendMessage('user', text);
    
    // Clear input
    messageInput.value = '';
    messageInput.focus();
    
    // Show typing indicator
    showTyping(true);
    isLoading = true;
    sendBtn.disabled = true;
    
    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: text }),
        });
        
        const data = await res.json();
        
        showTyping(false);
        if (res.ok) {
            appendMessage('bot', data.response, data.safety_category);
        } else {
            appendMessage('bot', '⚠️ Something went wrong. Please try again.', null);
        }
    } catch (err) {
        showTyping(false);
        appendMessage('bot', '⚠️ Unable to connect to the server. Please check that the server is running.', null);
    } finally {
        isLoading = false;
        sendBtn.disabled = false;
    }
}

// ---------- Append Message to Chat ----------
function appendMessage(role, content, safetyCategory = null) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}`;
    
    const bubbleDiv = document.createElement('div');
    bubbleDiv.className = 'message-bubble';
    
    if (safetyCategory) {
        bubbleDiv.classList.add(`safety-${safetyCategory}`);
    }
    
    if (role === 'bot') {
        bubbleDiv.innerHTML = renderMarkdown(content);
        
        // Add verified footer
        const verifiedDiv = document.createElement('div');
        verifiedDiv.className = 'message-verified';
        verifiedDiv.innerHTML = `
            <span class="verified-icon">🛡️</span>
            <span>Verified Health Information Helper</span>
        `;
        bubbleDiv.appendChild(verifiedDiv);
    } else {
        bubbleDiv.textContent = content;
    }
    
    msgDiv.appendChild(bubbleDiv);
    
    // Timestamp
    const timeSpan = document.createElement('span');
    timeSpan.className = 'message-time';
    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    timeSpan.textContent = role === 'bot' ? `${timeStr} • HealthBuddy` : timeStr;
    msgDiv.appendChild(timeSpan);
    
    chatArea.appendChild(msgDiv);
    scrollToBottom();
}

// ---------- Simple Markdown Renderer ----------
function renderMarkdown(text) {
    if (!text) return '';
    
    let html = text;
    
    // Escape HTML
    html = html.replace(/&/g, '&amp;')
               .replace(/</g, '&lt;')
               .replace(/>/g, '&gt;');
    
    // Horizontal rules
    html = html.replace(/^---$/gm, '<hr>');
    
    // Headers
    html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
    html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
    html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');
    
    // Bold
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    
    // Italic
    html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');
    
    // Inline code
    html = html.replace(/`(.+?)`/g, '<code>$1</code>');
    
    // Links
    html = html.replace(/\[(.+?)\]\((.+?)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    
    // Unordered lists
    html = html.replace(/^[\s]*[-•]\s+(.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>');
    
    // Numbered lists
    html = html.replace(/^\d+\.\s+(.+)$/gm, '<li>$1</li>');
    
    // Paragraphs
    html = html.replace(/\n\n/g, '</p><p>');
    
    // Line breaks
    html = html.replace(/\n/g, '<br>');
    
    if (!html.startsWith('<')) {
        html = '<p>' + html + '</p>';
    }
    
    return html;
}

// ---------- Typing Indicator ----------
function showTyping(show) {
    if (show) {
        typingIndicator.classList.add('visible');
        scrollToBottom();
    } else {
        typingIndicator.classList.remove('visible');
    }
}

// ---------- Scroll to Bottom ----------
function scrollToBottom() {
    requestAnimationFrame(() => {
        chatArea.scrollTop = chatArea.scrollHeight;
    });
}

// ---------- Clear Chat ----------
async function clearChat() {
    try {
        await fetch('/api/clear', { method: 'POST' });
    } catch (err) {
        console.error('Failed to clear history:', err);
    }
    
    // Remove all messages
    const messages = chatArea.querySelectorAll('.message');
    messages.forEach(msg => msg.remove());
    
    // Show welcome screen
    if (welcomeScreen) {
        welcomeScreen.style.display = 'flex';
    }
    
    messageInput.focus();
}
