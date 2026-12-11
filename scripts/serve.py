"""Start a loopback-only Streamlit instance and track only this project's PID."""
import argparse
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    import psutil

    from medical_ai_lab.core import LOGS, ROOT, initialize_paths, yaml_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    initialize_paths()
    port = yaml_config("project")["port"]
    state = LOGS / "streamlit.pid.json"
    url = f"http://127.0.0.1:{port}"
    app = str(ROOT / "app.py")

    def owned_process():
        try:
            recorded = json.loads(state.read_text(encoding="utf-8"))
            process = psutil.Process(recorded["pid"])
            if process.create_time() == recorded["created"] and app in process.cmdline():
                return process
        except (OSError, ValueError, KeyError, psutil.Error):
            pass
        return None

    def healthy():
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=0.75) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            return False

    process = owned_process()
    if args.stop:
        if process is not None:
            process.terminate()
            process.wait(timeout=8)
            state.unlink(missing_ok=True)
            print("Medical AI Lab stopped.")
        else:
            print("No recorded Medical AI Lab process.")
        return
    if not (sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix
            and importlib.util.find_spec("streamlit")):
        raise RuntimeError("An isolated Python 3.12 environment with Streamlit is required")
    if process is not None and healthy():
        if not args.no_browser:
            webbrowser.open(url)
        print(url)
        return
    with socket.socket() as probe:
        if os.name == "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError(f"Port {port} is occupied. Existing processes were preserved.") from error

    options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS} if (
        os.name == "nt") else {"start_new_session": True}
    with (LOGS / "streamlit.log").open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", app, "--server.address", "127.0.0.1",
             "--server.port", str(port), "--server.headless", "true"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **options,
        )
    try:
        parent = psutil.Process(process.pid)
        temp = state.with_suffix(f".{process.pid}.tmp")
        for _ in range(60):
            if process.poll() is not None:
                raise RuntimeError("Streamlit exited. See outputs/logs/streamlit.log")
            if not healthy():
                time.sleep(0.25)
                continue
            for candidate in [parent, *parent.children(recursive=True)]:
                try:
                    owned_listener = any(
                        conn.status == psutil.CONN_LISTEN and conn.laddr == ("127.0.0.1", port)
                        for conn in candidate.net_connections(kind="tcp")
                    )
                    if owned_listener and app in candidate.cmdline():
                        temp.write_text(json.dumps({"pid": candidate.pid,
                                                    "created": candidate.create_time()}),
                                        encoding="utf-8")
                        break
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            else:
                time.sleep(0.25)
                continue
            temp.replace(state)
            if not args.no_browser:
                webbrowser.open(url)
            print(url)
            return
        raise RuntimeError("Streamlit health endpoint timed out")
    except Exception:
        if process.poll() is None:
            for child in psutil.Process(process.pid).children(recursive=True):
                child.terminate()
            process.terminate()
        raise
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
