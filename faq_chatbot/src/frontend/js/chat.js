// AI Chat Widget - Frontend UI Only (Backend handles responses)

class ChatWidget {
  constructor() {
    this.isOpen = false;
    this.messages = [];
    this.isTyping = false;

    // DOM elements
    this.chatToggle = null;
    this.chatWindow = null;
    this.chatMessages = null;
    this.chatInput = null;
    this.chatSend = null;
    this.chatClose = null;

    this.init();
  }

  init() {
    this.setupDOM();
    this.setupEventListeners();
    this.addWelcomeMessage();
  }

  setupDOM() {
    this.chatToggle = document.getElementById("chat-toggle");
    this.chatWindow = document.getElementById("chat-window");
    this.chatMessages = document.getElementById("chat-messages");
    this.chatInput = document.getElementById("chat-input");
    this.chatSend = document.getElementById("chat-send");
    this.chatClose = document.getElementById("chat-close");
  }

  setupEventListeners() {
    // Toggle chat window
    this.chatToggle.addEventListener("click", () => this.toggleChat());
    this.chatClose.addEventListener("click", () => this.closeChat());

    // Send message
    this.chatSend.addEventListener("click", () => this.sendMessage());
    this.chatInput.addEventListener("keypress", (e) => {
      if (e.key === "Enter") {
        this.sendMessage();
      }
    });

    // Auto-resize input
    this.chatInput.addEventListener("input", () => this.adjustInputHeight());
  }

  addWelcomeMessage() {
    const welcomeMessage = {
      type: "bot",
      content: "Hello! I'm your SkillPulse assistant. How can I help you today?",
      timestamp: new Date(),
    };
    this.messages.push(welcomeMessage);
  }

  // === UI METHODS (KEEP) ===
  toggleChat() {
    this.isOpen ? this.closeChat() : this.openChat();
  }

  openChat() {
    this.isOpen = true;
    this.chatWindow.classList.add("active");
    this.chatToggle.classList.add("active");
    this.chatInput.focus();
    setTimeout(() => this.scrollToBottom(), 100);
  }

  closeChat() {
    this.isOpen = false;
    this.chatWindow.classList.remove("active");
    this.chatToggle.classList.remove("active");
  }

  async sendMessage() {
    const message = this.chatInput.value.trim();
    if (!message || this.isTyping) return;

    // Add user message to UI
    this.addMessage("user", message);
    this.chatInput.value = "";
    this.adjustInputHeight();

    // Show typing indicator and get response from backend
    this.showTypingIndicator();
    await this.generateResponse(message);
  }

  async generateResponse(userMessage) {
    try {
      // 🔗 Backend API call (ONLY data fetching)
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: userMessage })
      });

      const data = await response.json();
      this.hideTypingIndicator();

      if (!response.ok) {
        // Handle backend error responses
        const errorMessage = data.error || 'Server error occurred';
        this.addMessage("bot", `Error: ${errorMessage}`);
        return;
      }

      // Handle successful response
      if (data.response) {
        this.addMessage("bot", data.response);
      } else {
        this.addMessage("bot", "I received your message, but got an unexpected response format.");
      }

    } catch (error) {
      console.error('Chat error:', error);
      this.hideTypingIndicator();
      this.addMessage("bot", "Sorry, I'm having trouble connecting to the server. Please try again.");
    }
  }

  // === UI HELPER METHODS ===
  addMessage(type, content) {
    const message = { type, content, timestamp: new Date() };
    this.messages.push(message);
    this.renderMessage(message);
    this.scrollToBottom();
  }

  renderMessage(message) {
    const messageDiv = document.createElement("div");
    messageDiv.className = `message ${message.type}-message`;
    
    const contentDiv = document.createElement("div");  
    contentDiv.className = "message-content";
    contentDiv.innerHTML = `<p>${this.formatMessage(message.content)}</p>`;
    
    messageDiv.appendChild(contentDiv);
    this.chatMessages.appendChild(messageDiv);
  }

  formatMessage(content) {
    return content
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");
  }

  showTypingIndicator() {
    this.isTyping = true;
    this.chatSend.disabled = true;

    const typingDiv = document.createElement("div");
    typingDiv.className = "message bot-message typing-message";
    typingDiv.innerHTML = `
      <div class="typing-indicator">
        <div class="typing-dots">
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
        </div>
      </div>
    `;

    this.chatMessages.appendChild(typingDiv);
    this.scrollToBottom();
  }

  hideTypingIndicator() {
    const typingMessage = this.chatMessages.querySelector(".typing-message");
    if (typingMessage) typingMessage.remove();
    this.isTyping = false;
    this.chatSend.disabled = false;
  }

  adjustInputHeight() {
    this.chatInput.style.height = "auto";
    this.chatInput.style.height = Math.min(this.chatInput.scrollHeight, 120) + "px";
  }

  scrollToBottom() {
    this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
  }

  // === PUBLIC API ===
  addNotification(message) {
    this.addMessage("bot", message);
  }
}

// Initialize
let chatWidget;
document.addEventListener("DOMContentLoaded", () => {
  chatWidget = new ChatWidget();
  window.chatWidget = chatWidget; // Global access for main.js
}); 