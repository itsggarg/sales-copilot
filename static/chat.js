(() => {
  const form = document.getElementById("composer");
  const textarea = document.getElementById("message");
  const sendButton = document.getElementById("send-button");
  const messages = document.getElementById("messages");
  const status = document.getElementById("chat-status");
  if (!form || !textarea || !sendButton || !messages || !status) return;

  const arrow = sendButton.querySelector(".send-arrow");
  const spinner = sendButton.querySelector(".send-spinner");
  let sending = false;

  function addMessage(role, content, options = {}) {
    const row = document.createElement("article");
    row.className = `message-row ${role}${options.pending ? " pending" : ""}`;

    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = role === "user" ? messages.dataset.userInitial : "S";

    const body = document.createElement("div");
    body.className = "message-body";
    const author = document.createElement("p");
    author.className = "message-author";
    author.textContent = role === "user" ? messages.dataset.userName : "Sales Copilot";
    const messageContent = document.createElement("div");
    messageContent.className = `message-content${role === "assistant" ? " assistant-content" : ""}`;

    if (options.pending) {
      messageContent.setAttribute("aria-label", "Response is being generated");
      messageContent.append(document.createTextNode("Thinking"));
      const dots = document.createElement("span");
      dots.className = "thinking-dots";
      dots.setAttribute("aria-hidden", "true");
      for (let index = 0; index < 3; index += 1) {
        dots.append(document.createElement("span"));
      }
      messageContent.append(dots);
    } else if (options.html) {
      messageContent.innerHTML = content;
    } else {
      messageContent.textContent = content;
    }

    body.append(author, messageContent);
    row.append(avatar, body);
    messages.append(row);
    row.scrollIntoView({ behavior: "smooth", block: "end" });
    return messageContent;
  }

  function updateConversationTitle(title) {
    if (!title) return;
    const heading = document.querySelector(".topbar h1");
    if (heading) heading.textContent = title;
    document.title = `${title} · Sales Copilot`;
    const activeConversation = document.querySelector(".conversation-link.active");
    if (activeConversation) {
      activeConversation.textContent = title;
      activeConversation.title = title;
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = textarea.value.trim();
    if (sending || !message) return;

    sending = true;
    const formData = new FormData(form);
    formData.set("message", message);
    textarea.value = "";
    textarea.disabled = true;
    sendButton.disabled = true;
    sendButton.setAttribute("aria-label", "Sending message");
    arrow.hidden = true;
    spinner.hidden = false;
    status.textContent = "Sending your message. Waiting for a response.";

    const welcome = messages.querySelector(".welcome");
    if (welcome) welcome.remove();
    addMessage("user", message);
    const responseContent = addMessage("assistant", "", { pending: true });

    try {
      const response = await fetch(form.action, {
        method: "POST",
        body: formData,
        headers: {
          Accept: "application/json",
          "X-Requested-With": "XMLHttpRequest",
        },
      });
      let result;
      try {
        result = await response.json();
      } catch {
        throw new Error("The response could not be read. Please refresh and try again.");
      }
      if (!response.ok) throw new Error(result.error || "Unable to send your message.");

      responseContent.parentElement.parentElement.classList.remove("pending");
      responseContent.removeAttribute("aria-label");
      responseContent.innerHTML = result.answer_html;
      updateConversationTitle(result.title);
      status.textContent = "Response received.";
    } catch (error) {
      responseContent.parentElement.parentElement.classList.remove("pending");
      responseContent.removeAttribute("aria-label");
      responseContent.textContent = error instanceof Error
        ? `${error.message} Your message is still shown above.`
        : "Unable to send your message. Your message is still shown above.";
      status.textContent = "Unable to fetch a response.";
    } finally {
      sending = false;
      textarea.disabled = false;
      sendButton.disabled = false;
      sendButton.setAttribute("aria-label", "Send message");
      arrow.hidden = false;
      spinner.hidden = true;
      textarea.focus();
    }
  });
})();
