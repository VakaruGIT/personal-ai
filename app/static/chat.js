// Chat page: markdown rendering, streaming replies, stop / regenerate / edit, /skill autocomplete.
(function () {
  const root = document.getElementById("chat");
  if (!root) return;
  const chatId = root.dataset.chatId;
  const skills = JSON.parse(root.dataset.skills || "[]");
  const messages = document.getElementById("messages");
  const form = document.getElementById("composer");
  const input = document.getElementById("input");
  const sendBtn = document.getElementById("send");
  const suggest = document.getElementById("suggest");
  const editingBar = document.getElementById("editing");
  let controller = null; // AbortController of the running reply
  let replyId = null; // server id of the running reply, for Stop
  let editing = false;

  function renderMd(el, text) {
    el.innerHTML = DOMPurify.sanitize(marked.parse(text));
  }

  // Follow new output only while the reader is at the bottom: scrolling up to read
  // stops it, scrolling back down resumes it.
  let follow = true;
  messages.addEventListener("scroll", () => {
    follow = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 40;
  });

  function scrollDown(force) {
    if (force) follow = true;
    if (follow) messages.scrollTop = messages.scrollHeight;
  }

  function add(cls, text) {
    const empty = messages.querySelector(".empty");
    if (empty) empty.remove();
    const el = document.createElement("div");
    el.className = "msg " + cls;
    if (text !== undefined) el.textContent = text;
    messages.appendChild(el);
    scrollDown();
    return el;
  }

  function sourcesList(items) {
    const ol = document.createElement("ol");
    ol.className = "sources";
    for (const s of items) {
      const li = document.createElement("li");
      li.value = s.n;
      const a = document.createElement("a");
      a.href = `/library/f/${s.file_id}/raw` + (s.page ? `#page=${s.page}` : "");
      a.target = "_blank";
      a.rel = "noopener";
      a.title = s.snippet || "";
      a.textContent = s.file_name + (s.heading ? " › " + s.heading : "") + (s.page ? " · p." + s.page : "");
      const score = document.createElement("span");
      score.className = "muted";
      score.textContent = " " + s.score;
      li.append(a, score);
      ol.appendChild(li);
    }
    return ol;
  }

  // Render stored assistant messages.
  document.querySelectorAll(".msg.assistant .md").forEach((el) => renderMd(el, el.textContent));
  scrollDown(true);

  function setSending(on) {
    sendBtn.textContent = on ? "Stop" : "Send";
    sendBtn.classList.toggle("stop", on);
    if (on) document.querySelectorAll(".turn-actions").forEach((el) => el.remove());
  }

  // ---------- regenerate / edit the last question ----------
  const lastUser = () => [...messages.querySelectorAll(".msg.user")].pop();

  function dropLastTurn() {
    // Mirror the server's rewind: the question, answers, errors and "stopped" go; skill notes stay.
    const u = lastUser();
    if (!u) return;
    let el = u.nextElementSibling;
    u.remove();
    while (el) {
      const next = el.nextElementSibling;
      const keep = el.classList.contains("note") && !el.classList.contains("error") && el.textContent !== "stopped";
      if (!keep) el.remove();
      el = next;
    }
  }

  function setEditing(on) {
    editing = on;
    editingBar.hidden = !on;
    if (!on) input.value = "";
  }

  function refreshActions() {
    document.querySelectorAll(".turn-actions").forEach((el) => el.remove());
    if (controller || !lastUser()) return;
    const bar = document.createElement("div");
    bar.className = "turn-actions";
    const regen = document.createElement("button");
    regen.type = "button";
    regen.className = "ghost tiny";
    regen.textContent = "↻ Regenerate";
    regen.title = "Ask the last question again (uses the current model and settings)";
    regen.addEventListener("click", () => {
      setEditing(false);
      send("", true);
    });
    const edit = document.createElement("button");
    edit.type = "button";
    edit.className = "ghost tiny";
    edit.textContent = "✎ Edit question";
    edit.addEventListener("click", () => {
      input.value = lastUser().textContent;
      setEditing(true);
      input.focus();
    });
    bar.append(regen, edit);
    messages.appendChild(bar);
  }

  document.getElementById("cancel-edit").addEventListener("click", () => setEditing(false));

  async function stopReply() {
    // Ask the server to stop (it saves the partial answer and ends the stream). If it has
    // nothing running or doesn't end the stream soon, cut the connection.
    const c = controller;
    sendBtn.disabled = true;
    try {
      if (!replyId) throw new Error("reply not started yet");
      const r = await fetch(`/chat/${chatId}/stop`, { method: "POST", body: new URLSearchParams({ reply: replyId }) });
      if (!(await r.json()).stopped) c.abort();
      else setTimeout(() => controller === c && c.abort(), 5000);
    } catch (e) {
      c.abort();
    }
  }

  async function send(text, redo = false) {
    controller = new AbortController();
    setSending(true);
    input.value = "";
    hideSuggest();
    let bubble = null, mdEl = null, thinkEl = null, raw = "", sources = null, pending = false;
    let accepted = false; // server echoed the message (or ran its commands)

    let waiting = null; // "…" placeholder until the model produces something
    const showWaiting = () => {
      if (!waiting && !bubble) waiting = add("assistant waiting", "loading model / thinking…");
    };
    const ensureBubble = () => {
      if (!bubble) {
        bubble = waiting || add("assistant");
        waiting = null;
        bubble.className = "msg assistant";
        bubble.textContent = "";
        mdEl = document.createElement("div");
        mdEl.className = "md";
        bubble.appendChild(mdEl);
      }
    };
    const flush = () => {
      pending = false;
      renderMd(mdEl, raw);
      scrollDown();
    };

    try {
      const body = new URLSearchParams({ text });
      if (redo) body.set("redo", "1");
      const res = await fetch(`/chat/${chatId}/send`, { method: "POST", body, signal: controller.signal });
      if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl);
          buf = buf.slice(nl + 1);
          if (!line) continue;
          const ev = JSON.parse(line);
          if (ev.type === "started") {
            replyId = ev.reply;
          } else if (ev.type === "user") {
            accepted = true;
            if (redo) dropLastTurn(); // the server has rewound: mirror it only now
            add("user", ev.text);
            scrollDown(true); // own message: jump to it
            const cur = document.querySelector(".chat-list li.current a");
            if (cur && cur.textContent.trim() === "New chat") cur.textContent = ev.text.split("\n")[0].slice(0, 60);
            showWaiting();
          } else if (ev.type === "note" || ev.type === "warning") {
            add("note", ev.text);
          } else if (ev.type === "error") {
            add("note error", ev.text);
          } else if (ev.type === "panel") {
            accepted = true;
            htmx.ajax("GET", `/chat/${chatId}/panel`, { target: "#panel", swap: "outerHTML" });
          } else if (ev.type === "sources") {
            sources = ev.items;
          } else if (ev.type === "thinking") {
            ensureBubble();
            if (!thinkEl) {
              const d = document.createElement("details");
              d.className = "thinking";
              d.innerHTML = "<summary>thinking</summary>";
              thinkEl = document.createElement("div");
              thinkEl.className = "pre";
              d.appendChild(thinkEl);
              bubble.insertBefore(d, mdEl);
            }
            thinkEl.textContent += ev.text;
          } else if (ev.type === "token") {
            ensureBubble();
            raw += ev.text;
            if (!pending) {
              pending = true;
              requestAnimationFrame(flush);
            }
          } else if (ev.type === "stopped") {
            add("note", "stopped");
          } else if (ev.type === "done") {
            if (bubble && ev.tokens_per_sec) {
              const meta = document.createElement("div");
              meta.className = "muted small";
              meta.textContent = `${ev.tokens_per_sec} tok/s`;
              bubble.appendChild(meta);
            }
          }
        }
      }
    } catch (err) {
      if (redo && !accepted) {
        // Unknown whether the server rewound before the failure: reload to show its truth.
        location.reload();
        return;
      }
      if (err.name === "AbortError") add("note", "stopped");
      else add("note error", "request failed: " + err.message);
    } finally {
      if (waiting) waiting.remove();
      if (!accepted && !input.value) input.value = text; // nothing happened: give the text back
      if (redo && accepted) { // a failed edit stays in edit mode
        editing = false;
        editingBar.hidden = true;
      }
      if (bubble) {
        renderMd(mdEl, raw);
        if (sources && sources.length) bubble.appendChild(sourcesList(sources));
      }
      controller = null;
      replyId = null;
      sendBtn.disabled = false;
      setSending(false);
      refreshActions();
      input.focus();
      scrollDown();
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (controller) return stopReply(); // the button is "Stop" while streaming
    const text = input.value.trim();
    if (!text) return;
    if (editing) {
      send(text, true);
    } else {
      send(text);
    }
  });

  // ---------- /skill autocomplete ----------
  let matches = [], active = 0;

  function hideSuggest() {
    suggest.hidden = true;
    matches = [];
  }

  function showSuggest() {
    const m = input.value.match(/^(?:\/[a-z0-9-]+\s+)*\/([a-z0-9-]*)$/);
    if (!m) return hideSuggest();
    matches = ["off", ...skills].filter((s) => s.startsWith(m[1]));
    if (!matches.length) return hideSuggest();
    active = Math.min(active, matches.length - 1);
    suggest.innerHTML = "";
    matches.forEach((s, i) => {
      const b = document.createElement("div");
      b.className = "opt" + (i === active ? " active" : "");
      b.textContent = "/" + s + (s === "off" ? "  (clear skills)" : "");
      b.addEventListener("mousedown", (e) => {
        e.preventDefault();
        complete(s);
      });
      suggest.appendChild(b);
    });
    suggest.hidden = false;
  }

  function complete(slug) {
    input.value = input.value.replace(/\/[a-z0-9-]*$/, "/" + slug + " ");
    hideSuggest();
    input.focus();
  }

  input.addEventListener("input", () => {
    active = 0;
    showSuggest();
  });

  input.addEventListener("keydown", (e) => {
    if (!suggest.hidden && matches.length) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        active = (active + (e.key === "ArrowDown" ? 1 : matches.length - 1)) % matches.length;
        showSuggest();
        return;
      }
      if (e.key === "Tab" || e.key === "Enter") {
        e.preventDefault();
        complete(matches[active]);
        return;
      }
      if (e.key === "Escape") return hideSuggest();
    }
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!controller) form.requestSubmit(); // Enter never stops a reply, only the button does
    }
    if (e.key === "Escape" && editing) setEditing(false);
  });
  refreshActions(); // last: needs every const above to be initialised
})();
