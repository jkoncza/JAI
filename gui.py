"""JAI GUI — same tkinter window, bugs fixed.

Fixes vs. the original gui.py:
  1. generate() used to run on the main (UI) thread, freezing
     the whole window until the answer finished. It now runs in
     a background thread; the Send button is disabled while
     thinking and a status line shows what is happening.
  2. The original crashed on startup if the model/checkpoint
     was missing, because `import chat` loaded the model. chat
     now loads lazily, so the window opens and shows a clear
     error in the chat area instead of dying silently.
  3. The chat box is now read-only (you couldn't accidentally
     edit history before), scrollable, and wrapped; Enter sends,
     there is a Clear button, and empty input is ignored.
  4. Long answers are inserted safely from the worker thread
     via window.after(), instead of touching tkinter widgets
     from another thread (which is not thread-safe).
"""
import threading
import tkinter as tk
from tkinter import scrolledtext

import chat as chat_module


def main():
    window = tk.Tk()
    window.title("JAI")
    window.geometry("800x600")

    chatbox = scrolledtext.ScrolledText(window, wrap="word", state="disabled")
    chatbox.pack(fill="both", expand=True, padx=8, pady=8)

    status = tk.Label(window, text="Ready.", anchor="w")
    status.pack(fill="x", padx=8)

    entry = tk.Entry(window)
    entry.pack(fill="x", padx=8, pady=(0, 4))

    def append(text):
        chatbox.configure(state="normal")
        chatbox.insert(tk.END, text)
        chatbox.see(tk.END)
        chatbox.configure(state="disabled")

    def set_status(text):
        status.configure(text=text)

    def send():
        text = entry.get().strip()
        if not text:
            return
        entry.delete(0, tk.END)
        append(f"\nYou: {text}\n")
        button.configure(state="disabled")
        entry.configure(state="disabled")
        set_status("JAI is thinking...")

        def _work():
            try:
                answer = chat_module.generate(text)
            except Exception as exc:  # show the error, don't crash
                answer = f"[Error: {exc}]"
            def _done():
                append(f"JAI: {answer}\n")
                button.configure(state="normal")
                entry.configure(state="normal")
                entry.focus_set()
                set_status("Ready.")
            window.after(0, _done)

        threading.Thread(target=_work, daemon=True).start()

    def clear():
        chatbox.configure(state="normal")
        chatbox.delete("1.0", tk.END)
        chatbox.configure(state="disabled")

    button = tk.Button(window, text="Send", command=send)
    button.pack(side="left", padx=8, pady=4)
    tk.Button(window, text="Clear", command=clear).pack(side="left", pady=4)

    entry.bind("<Return>", lambda _event: send())
    entry.focus_set()
    append("JAI ready. Type a message and press Send (or Enter).\n")
    window.mainloop()


if __name__ == "__main__":
    main()
