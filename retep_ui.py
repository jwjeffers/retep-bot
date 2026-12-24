from __future__ import annotations
"""
Retep Desktop Control Panel (Windows Taskbar UI).

Provides a clean dark-mode desktop interface on the Windows taskbar to start,
stop, restart, and monitor both the local CPU-only llama-server (Retep 3B QLoRA)
and the Retep Discord bot, with live log streaming and clean process shutdown.
"""

import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import scrolledtext

ROOT_DIR = Path(__file__).resolve().parent
PYTHON_EXE = ROOT_DIR / ".venv-train" / "Scripts" / "python.exe"
BOT_SCRIPT = ROOT_DIR / "bot.py"
LLAMA_SERVER_EXE = ROOT_DIR / "training" / "tools" / "llama_cpp" / "bin" / "llama-server.exe"
GGUF_3B = ROOT_DIR / "training" / "outputs" / "retep-3b" / "retep-3b-q4_k_m.gguf"
GGUF_8B = ROOT_DIR / "training" / "outputs" / "retep-8b" / "retep-8b-q4_k_m.gguf"
MODEL_OPTIONS: dict[str, Path] = {
    "Retep 8B (Smart — 4.7 GB)": GGUF_8B,
    "Retep 3B (Fast — 1.88 GB)": GGUF_3B,
}
ICON_FILE = ROOT_DIR / "retep.ico"
UI_LOG_FILE = ROOT_DIR / "retep_ui.log"
PREFS_FILE = ROOT_DIR / "retep_ui_prefs.json"
LLM_HEALTH_URL = "http://127.0.0.1:8080/health"
LLM_CHAT_URL = "http://127.0.0.1:8080"

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000 if sys.platform == "win32" else 0

# Discord-inspired dark theme palette
BG_MAIN = "#1e1f22"
BG_CARD = "#2b2d31"
BG_LOG = "#111214"
FG_TEXT = "#f2f3f5"
FG_MUTED = "#949ba4"
ACCENT_BLUE = "#5865f2"
ACCENT_GREEN = "#23a55a"
ACCENT_RED = "#da373c"
ACCENT_YELLOW = "#f0b232"
BTN_NEUTRAL = "#4e5058"


def _kill_process_tree(proc: subprocess.Popen | None) -> None:
    """Terminate a process and all its children cleanly on Windows."""
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
                timeout=5,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _is_llm_healthy() -> bool:
    try:
        with urllib.request.urlopen(LLM_HEALTH_URL, timeout=1.2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _make_taskbar_icon(root: tk.Tk) -> tk.PhotoImage:
    """Draw a crisp 32x32 Discord-blurple 'R' icon programmatically (zero extra files)."""
    size = 32
    img = tk.PhotoImage(width=size, height=size)
    # Rounded square background in blurple
    for y in range(size):
        for x in range(size):
            dx = min(x, size - 1 - x)
            dy = min(y, size - 1 - y)
            if dx + dy >= 5:
                img.put(ACCENT_BLUE, (x, y))
    # Bold white 'R' glyph
    glyph = [
        "11111100",
        "11000110",
        "11000110",
        "11111100",
        "11001100",
        "11000110",
        "11000110",
    ]
    ox, oy = 8, 6
    scale = 2
    for r, row in enumerate(glyph):
        for c, ch in enumerate(row):
            if ch == "1":
                for sy in range(scale):
                    for sx in range(scale):
                        img.put("#ffffff", (ox + c * scale + sx, oy + r * scale + sy))
    return img


class RetepControlApp:
    def __init__(self, root: tk.Tk, auto_start: bool = True):
        self.root = root
        self.root.title("Retep Bot Control")
        self.root.geometry("820x520")
        self.root.minsize(740, 440)
        self.root.configure(bg=BG_MAIN)

        self._icon = _make_taskbar_icon(self.root)
        self.root.iconphoto(True, self._icon)
        if ICON_FILE.exists():
            try:
                self.root.iconbitmap(str(ICON_FILE))
            except Exception:
                pass

        self.llm_proc: subprocess.Popen | None = None
        self.bot_proc: subprocess.Popen | None = None
        self._busy = False
        self._llm_healthy = False
        self._closing = False
        self._log_queue: queue.Queue[str] = queue.Queue()
        prefs = self._load_prefs()
        default_model = prefs.get("model") or (
            "Retep 8B (Smart — 4.7 GB)" if GGUF_8B.exists() else "Retep 3B (Fast — 1.88 GB)"
        )
        if default_model not in MODEL_OPTIONS or not MODEL_OPTIONS[default_model].exists():
            default_model = "Retep 8B (Smart — 4.7 GB)" if GGUF_8B.exists() else "Retep 3B (Fast — 1.88 GB)"
        self._model_var = tk.StringVar(value=default_model)
        self._game_mode: bool = bool(prefs.get("game_mode", False))

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Center on screen and briefly pop to front so it's immediately visible
        self.root.update_idletasks()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x = max(40, (sw - 760) // 2)
        y = max(40, (sh - 500) // 2)
        self.root.geometry(f"760x500+{x}+{y}")
        self.root.deiconify()
        self.root.attributes("-topmost", True)
        self.root.lift()
        self.root.after(1200, lambda: self.root.attributes("-topmost", False))

        threading.Thread(target=self._health_worker, daemon=True).start()
        self._poll_logs()
        self._poll_status()

        if auto_start:
            self.root.after(400, self.start_retep)

    def bring_to_front(self) -> None:
        """Restore and raise the window if minimized or behind other apps."""
        try:
            self.root.state("normal")
            self.root.deiconify()
            self.root.attributes("-topmost", True)
            self.root.lift()
            self.root.focus_force()
            self.root.after(500, lambda: self.root.attributes("-topmost", False))
        except Exception:
            pass

    def _build_ui(self) -> None:
        # Header
        header = tk.Frame(self.root, bg=BG_MAIN, padx=18, pady=14)
        header.pack(fill="x")

        title_frame = tk.Frame(header, bg=BG_MAIN)
        title_frame.pack(side="left")

        tk.Label(
            title_frame,
            text="Retep Control Panel",
            font=("Segoe UI", 16, "bold"),
            fg=FG_TEXT,
            bg=BG_MAIN,
        ).pack(anchor="w")

        self.subtitle_lbl = tk.Label(
            title_frame,
            text=self._subtitle_text(),
            font=("Segoe UI", 9),
            fg=FG_MUTED,
            bg=BG_MAIN,
        )
        self.subtitle_lbl.pack(anchor="w")

        # Right-side controls: Game Mode toggle + Brain selector
        controls_right = tk.Frame(header, bg=BG_MAIN)
        controls_right.pack(side="right")

        game_frame = tk.Frame(controls_right, bg=BG_MAIN)
        game_frame.pack(side="left", padx=(0, 12))
        tk.Label(
            game_frame, text="PERFORMANCE",
            font=("Segoe UI", 7, "bold"), fg=FG_MUTED, bg=BG_MAIN,
        ).pack(anchor="e")
        self.game_btn = tk.Button(
            game_frame,
            text="",
            command=self.toggle_game_mode,
            fg="#ffffff",
            activeforeground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.game_btn.pack(anchor="e", pady=(2, 0))
        self._refresh_game_btn()

        # Brain selector (auto-picks 8B once exported, or lets you swap 3B / 8B anytime)
        model_frame = tk.Frame(controls_right, bg=BG_MAIN)
        model_frame.pack(side="left")
        tk.Label(
            model_frame, text="ACTIVE BRAIN",
            font=("Segoe UI", 7, "bold"), fg=FG_MUTED, bg=BG_MAIN,
        ).pack(anchor="e")
        self.model_menu = tk.OptionMenu(
            model_frame, self._model_var, *MODEL_OPTIONS.keys(), command=self._on_model_change
        )
        self.model_menu.configure(
            bg=BG_CARD, fg=FG_TEXT, activebackground=ACCENT_BLUE, activeforeground="#ffffff",
            highlightthickness=0, relief="flat", font=("Segoe UI", 9, "bold"), padx=8, pady=4,
        )
        self.model_menu["menu"].configure(bg=BG_CARD, fg=FG_TEXT, activebackground=ACCENT_BLUE, activeforeground="#ffffff")
        self.model_menu.pack(anchor="e", pady=(2, 0))

        # Status cards bar
        status_bar = tk.Frame(self.root, bg=BG_MAIN, padx=18, pady=4)
        status_bar.pack(fill="x")

        # LLM card
        llm_card = tk.Frame(status_bar, bg=BG_CARD, padx=14, pady=10)
        llm_card.pack(side="left", fill="x", expand=True, padx=(0, 8))
        tk.Label(
            llm_card, text="LLM BRAIN (llama-server :8080)",
            font=("Segoe UI", 8, "bold"), fg=FG_MUTED, bg=BG_CARD,
        ).pack(anchor="w")
        self.llm_status_lbl = tk.Label(
            llm_card, text="● Stopped",
            font=("Segoe UI", 11, "bold"), fg=ACCENT_RED, bg=BG_CARD,
        )
        self.llm_status_lbl.pack(anchor="w", pady=(2, 0))

        # Bot card
        bot_card = tk.Frame(status_bar, bg=BG_CARD, padx=14, pady=10)
        bot_card.pack(side="left", fill="x", expand=True, padx=(8, 0))
        tk.Label(
            bot_card, text="DISCORD BOT (deciduous tree)",
            font=("Segoe UI", 8, "bold"), fg=FG_MUTED, bg=BG_CARD,
        ).pack(anchor="w")
        self.bot_status_lbl = tk.Label(
            bot_card, text="● Stopped",
            font=("Segoe UI", 11, "bold"), fg=ACCENT_RED, bg=BG_CARD,
        )
        self.bot_status_lbl.pack(anchor="w", pady=(2, 0))

        # Action buttons bar
        btn_bar = tk.Frame(self.root, bg=BG_MAIN, padx=18, pady=12)
        btn_bar.pack(fill="x")

        self.start_btn = self._make_btn(btn_bar, "▶  Start Retep", ACCENT_GREEN, self.start_retep)
        self.start_btn.pack(side="left", padx=(0, 8))

        self.stop_btn = self._make_btn(btn_bar, "⏹  Stop Retep", ACCENT_RED, self.stop_retep)
        self.stop_btn.pack(side="left", padx=(0, 8))

        self.restart_btn = self._make_btn(btn_bar, "↻  Restart", ACCENT_BLUE, self.restart_retep)
        self.restart_btn.pack(side="left", padx=(0, 8))

        self.chat_btn = self._make_btn(btn_bar, "Local Chat", BTN_NEUTRAL, lambda: webbrowser.open(LLM_CHAT_URL))
        self.chat_btn.pack(side="left", padx=(0, 8))

        self.dash_btn = self._make_btn(btn_bar, "Brain Dashboard", ACCENT_BLUE, self.open_dashboard)
        self.dash_btn.pack(side="left", padx=(0, 8))

        self.clear_btn = self._make_btn(btn_bar, "Clear Logs", BTN_NEUTRAL, self._clear_logs)
        self.clear_btn.pack(side="right")

        # Live log viewer
        log_frame = tk.Frame(self.root, bg=BG_MAIN, padx=18)
        log_frame.pack(fill="both", expand=True, pady=(0, 14))

        tk.Label(
            log_frame, text="LIVE ACTIVITY LOG",
            font=("Segoe UI", 8, "bold"), fg=FG_MUTED, bg=BG_MAIN,
        ).pack(anchor="w", pady=(0, 4))

        self.log_box = scrolledtext.ScrolledText(
            log_frame,
            bg=BG_LOG,
            fg="#dbdee1",
            insertbackground=FG_TEXT,
            font=("Consolas", 9),
            relief="flat",
            borderwidth=6,
            state="disabled",
            wrap="word",
        )
        self.log_box.pack(fill="both", expand=True)

    def _make_btn(self, parent: tk.Widget, text: str, bg: str, cmd) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg="#ffffff",
            activebackground=bg,
            activeforeground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=14,
            pady=7,
            cursor="hand2",
        )

    def _append_log(self, line: str) -> None:
        self._log_queue.put(line)

    def _clear_logs(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _poll_logs(self) -> None:
        flushed = []
        while not self._log_queue.empty() and len(flushed) < 50:
            try:
                flushed.append(self._log_queue.get_nowait())
            except queue.Empty:
                break
        if flushed:
            self.log_box.configure(state="normal")
            for line in flushed:
                # Tcl/Tk 8.6 on Windows raises TclError on non-BMP emojis (> U+FFFF)
                safe_line = "".join(ch if ord(ch) <= 0xFFFF else "" for ch in line)
                self.log_box.insert("end", safe_line + "\n")
            # Keep last ~800 lines so RAM stays tiny
            if int(self.log_box.index("end-1c").split(".")[0]) > 800:
                self.log_box.delete("1.0", "200.0")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.root.after(150, self._poll_logs)

    def _stream_output(self, proc: subprocess.Popen, prefix: str) -> None:
        if proc.stdout is None:
            return
        try:
            for raw in iter(proc.stdout.readline, ""):
                if not raw:
                    break
                text = raw.rstrip("\r\n")
                if text:
                    self._append_log(f"[{prefix}] {text}")
        except Exception:
            pass

    def _health_worker(self) -> None:
        """Poll llama-server health off the UI thread so Tkinter never freezes."""
        while not self._closing:
            self._llm_healthy = _is_llm_healthy()
            time.sleep(1.5)

    def _poll_status(self) -> None:
        llm_proc_alive = self.llm_proc is not None and self.llm_proc.poll() is None
        llm_healthy = self._llm_healthy
        llm_alive = llm_proc_alive or llm_healthy
        bot_alive = self.bot_proc is not None and self.bot_proc.poll() is None

        if llm_alive:
            if llm_healthy:
                sel = self._model_var.get()
                tag = "8B QLoRA" if "8B" in sel and GGUF_8B.exists() else "3B QLoRA"
                mode_tag = " • Game Mode" if self._game_mode else ""
                self.llm_status_lbl.configure(text=f"● Online ({tag}{mode_tag})", fg=ACCENT_GREEN)
            else:
                self.llm_status_lbl.configure(text="● Loading model...", fg=ACCENT_YELLOW)
        else:
            self.llm_status_lbl.configure(text="● Stopped", fg=ACCENT_RED)

        if bot_alive:
            self.bot_status_lbl.configure(text="● Online", fg=ACCENT_GREEN)
        else:
            self.bot_status_lbl.configure(text="● Stopped", fg=ACCENT_RED)

        self.start_btn.configure(state="disabled" if (self._busy or (llm_alive and bot_alive)) else "normal")
        self.stop_btn.configure(state="normal" if (llm_alive or bot_alive) and not self._busy else "disabled")
        self.restart_btn.configure(state="disabled" if self._busy else "normal")

        self.root.after(500, self._poll_status)

    def _load_prefs(self) -> dict:
        try:
            if PREFS_FILE.exists():
                return json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    def _save_prefs(self) -> None:
        try:
            PREFS_FILE.write_text(
                json.dumps({"model": self._model_var.get(), "game_mode": self._game_mode}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _subtitle_text(self) -> str:
        if self._game_mode:
            return "GAME MODE ON  •  Low CPU priority (4 threads) • 0% GPU VRAM (max FPS)"
        return "Normal Mode  •  Full CPU speed (6/12 threads) • 0% GPU VRAM"

    def _refresh_game_btn(self) -> None:
        if self._game_mode:
            self.game_btn.configure(text="Game Mode: ON", bg=ACCENT_GREEN, activebackground=ACCENT_GREEN)
        else:
            self.game_btn.configure(text="Game Mode: OFF", bg=BTN_NEUTRAL, activebackground=BTN_NEUTRAL)
        if hasattr(self, "subtitle_lbl"):
            self.subtitle_lbl.configure(text=self._subtitle_text())

    def toggle_game_mode(self) -> None:
        """Toggle low-overhead Game Mode (Below Normal CPU priority, capped threads, 0% GPU)."""
        self._game_mode = not self._game_mode
        self._save_prefs()
        self._refresh_game_btn()
        state_lbl = "ON (4 threads, low CPU priority, 0% GPU)" if self._game_mode else "OFF (full CPU speed)"
        self._append_log(f"[UI] Game Mode -> {state_lbl}")
        running = (self.bot_proc is not None and self.bot_proc.poll() is None) or self._llm_healthy
        if running:
            self._append_log("[UI] Applying Game Mode settings — restarting Retep...")
            self.restart_retep()

    def _selected_gguf(self) -> Path:
        chosen = MODEL_OPTIONS.get(self._model_var.get(), GGUF_3B)
        if chosen.exists():
            return chosen
        if GGUF_3B.exists():
            self._model_var.set("Retep 3B (Fast — 1.88 GB)")
            return GGUF_3B
        return chosen

    def _on_model_change(self, selection: str) -> None:
        path = MODEL_OPTIONS.get(selection, GGUF_3B)
        if not path.exists():
            self._append_log(f"[UI] {selection} isn't exported yet ({path.name}) — staying on 3B until ready.")
            self._model_var.set("Retep 3B (Fast — 1.88 GB)")
            return
        self._save_prefs()
        self._append_log(f"[UI] Switched active brain to {selection} — restarting Retep...")
        self.restart_retep()

    def open_dashboard(self) -> None:
        """Refresh live ML/DB stats and open Retep's interactive Brain Dashboard in the browser."""
        def _worker() -> None:
            try:
                from core.dashboard import generate_dashboard
                self._append_log("[UI] Generating fresh Brain Dashboard...")
                path = generate_dashboard()
                webbrowser.open(path.as_uri())
                self._append_log(f"[UI] Opened Brain Dashboard: {path.name}")
            except Exception as e:
                self._append_log(f"[UI] Failed to open Brain Dashboard: {e}")

        threading.Thread(target=_worker, daemon=True).start()

    def start_retep(self) -> None:
        if self._busy:
            return
        self._busy = True
        threading.Thread(target=self._start_worker, daemon=True).start()

    def _start_worker(self) -> None:
        try:
            proc_flags = CREATE_NO_WINDOW | (BELOW_NORMAL_PRIORITY_CLASS if self._game_mode else 0)
            llm_threads = "4" if self._game_mode else "6"
            llm_batch_threads = "6" if self._game_mode else "12"
            mode_desc = "Game Mode (4/6 threads, low priority, 0% GPU)" if self._game_mode else "CPU-only (6/12 threads, 0% GPU)"

            # 1. Start llama-server if not already running
            if not _is_llm_healthy():
                gguf_path = self._selected_gguf()
                if not LLAMA_SERVER_EXE.exists() or not gguf_path.exists():
                    self._append_log(f"[UI] ERROR: llama-server.exe or {gguf_path.name} missing!")
                else:
                    self._append_log(f"[UI] Starting {gguf_path.name} — {mode_desc}...")
                    self.llm_proc = subprocess.Popen(
                        [
                            str(LLAMA_SERVER_EXE),
                            "-m", str(gguf_path),
                            "--host", "127.0.0.1",
                            "--port", "8080",
                            "--ctx-size", "2048",
                            "--threads", llm_threads,
                            "--threads-batch", llm_batch_threads,
                            "--flash-attn", "on",
                            "--cache-reuse", "64",
                        ],
                        cwd=str(ROOT_DIR),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=proc_flags,
                    )
                    for _ in range(30):
                        if _is_llm_healthy():
                            self._append_log("[UI] LLM Brain ready on http://127.0.0.1:8080")
                            break
                        time.sleep(0.5)
            else:
                self._append_log("[UI] LLM Brain already running on :8080")

            # 2. Start Discord bot
            if self.bot_proc is None or self.bot_proc.poll() is not None:
                py_bin = PYTHON_EXE if PYTHON_EXE.exists() else Path(sys.executable)
                self._append_log("[UI] Starting Retep Discord bot...")
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
                env["RETEP_GAME_MODE"] = "1" if self._game_mode else "0"
                self.bot_proc = subprocess.Popen(
                    [str(py_bin), str(BOT_SCRIPT)],
                    cwd=str(ROOT_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    creationflags=proc_flags,
                )
                threading.Thread(
                    target=self._stream_output,
                    args=(self.bot_proc, "Retep"),
                    daemon=True,
                ).start()
        finally:
            self._busy = False

    def stop_retep(self) -> None:
        if self._busy:
            return
        self._busy = True
        threading.Thread(target=self._stop_worker, daemon=True).start()

    def _stop_worker(self) -> None:
        try:
            self._append_log("[UI] Stopping Retep bot and LLM server...")
            _kill_process_tree(self.bot_proc)
            self.bot_proc = None
            _kill_process_tree(self.llm_proc)
            self.llm_proc = None
            self._append_log("[UI] Retep stopped cleanly.")
        finally:
            self._busy = False

    def restart_retep(self) -> None:
        if self._busy:
            return
        self._busy = True

        def _worker():
            try:
                self._append_log("[UI] Restarting Retep...")
                _kill_process_tree(self.bot_proc)
                self.bot_proc = None
                _kill_process_tree(self.llm_proc)
                self.llm_proc = None
                time.sleep(1.0)
            finally:
                self._busy = False
            self.start_retep()

        threading.Thread(target=_worker, daemon=True).start()

    def on_close(self) -> None:
        self._closing = True
        self._append_log("[UI] Shutting down...")
        _kill_process_tree(self.bot_proc)
        _kill_process_tree(self.llm_proc)
        self.root.destroy()


def _acquire_single_instance_lock() -> socket.socket | None:
    """Bind a local port to enforce one Control Panel; if already running, wake it up."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 49173))
        sock.listen(5)
        return sock
    except OSError:
        sock.close()
        # Tell the existing Retep Control Panel to pop back to the foreground
        try:
            with socket.create_connection(("127.0.0.1", 49173), timeout=1.0) as client:
                client.sendall(b"SHOW")
        except OSError:
            pass
        return None


def _start_wakeup_listener(lock_sock: socket.socket, app: RetepControlApp) -> None:
    """Listen for SHOW signals from duplicate launches and restore the window."""
    def _serve() -> None:
        lock_sock.settimeout(1.0)
        while not app._closing:
            try:
                conn, _ = lock_sock.accept()
                with conn:
                    conn.recv(16)
                app.root.after(0, app.bring_to_front)
            except socket.timeout:
                continue
            except OSError:
                break
    threading.Thread(target=_serve, daemon=True).start()


def main() -> None:
    # Give the app its own Windows Taskbar AppUserModelID so it shows our Retep icon cleanly
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Retep.ControlPanel.1")
        except Exception:
            pass

    lock_sock = _acquire_single_instance_lock()
    if lock_sock is None:
        return  # Existing Retep Control Panel was just brought to the front
    try:
        root = tk.Tk()
        app = RetepControlApp(root, auto_start=True)
        _start_wakeup_listener(lock_sock, app)
        root.mainloop()
    except Exception:
        import traceback
        UI_LOG_FILE.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        lock_sock.close()


if __name__ == "__main__":
    main()
