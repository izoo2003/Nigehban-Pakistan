"""Start the single-camera demo: Redis, storage, API, and the video pipeline."""

from __future__ import annotations

import argparse
import logging
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic.config import PipelineConfig, load_config
from traffic.events.bus import EventBusError
from traffic.events.bus_factory import create_event_bus, resolve_redis_url

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MEMURAI_SERVICE = "Memurai"
POLL_S = 0.25
REDIS_WAIT_S = 20.0
DB_WAIT_S = 30.0
API_WAIT_S = 30.0
HTTP_TIMEOUT_S = 2.0
STOP_WAIT_S = 8.0
LOCAL_REDIS_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass
class Child:
    name: str
    process: subprocess.Popen[bytes]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", type=Path)
    return parser.parse_args()


def resolve_config_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def redis_reachable(config: PipelineConfig) -> bool:
    bus = create_event_bus(config.event_bus)
    try:
        bus.ping()
        return True
    except EventBusError:
        return False
    finally:
        bus.close()


def redis_is_local(config: PipelineConfig) -> bool:
    host = urlparse(resolve_redis_url(config.event_bus)).hostname
    return host in LOCAL_REDIS_HOSTS


def start_memurai() -> None:
    if sys.platform != "win32":
        sys.exit(
            "Redis is not reachable. Start a Redis server, then run this command again."
        )
    logger.info("Redis is not reachable. Starting the %s service.", MEMURAI_SERVICE)
    completed = subprocess.run(
        ["sc.exe", "start", MEMURAI_SERVICE],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (completed.stdout or "") + (completed.stderr or "")
    # 1056 means the service is already running. Ping decides whether Redis works.
    if completed.returncode not in {0, 1056} and "1056" not in output:
        sys.exit(
            f"Could not start {MEMURAI_SERVICE}: {output.strip() or completed.returncode}\n"
            "From an elevated PowerShell run: Start-Service Memurai"
        )


def wait_for_redis(config: PipelineConfig) -> None:
    deadline = time.monotonic() + REDIS_WAIT_S
    while time.monotonic() < deadline:
        if redis_reachable(config):
            logger.info("Redis is reachable.")
            return
        time.sleep(POLL_S)
    sys.exit("Redis did not become reachable. Check Memurai and event_bus.redis_url.")


def ensure_redis(config: PipelineConfig) -> None:
    if config.event_bus.backend != "redis":
        sys.exit("The demo needs event_bus.backend: redis so the processes can share events.")
    if redis_reachable(config):
        logger.info("Redis is reachable.")
        return
    if not redis_is_local(config):
        sys.exit(
            "Redis is not reachable at the configured URL. Start that server, then retry."
        )
    start_memurai()
    wait_for_redis(config)


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def start_script(
    script: str, config_path: Path, extra_args: list[str] | None = None
) -> Child:
    creationflags = 0
    if sys.platform == "win32":
        # Keep Ctrl+C in this launcher so it can stop the children itself.
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
    command = [
        sys.executable,
        str(ROOT / "scripts" / script),
        "--config",
        str(config_path),
    ]
    if extra_args:
        command.extend(extra_args)
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        creationflags=creationflags,
    )
    logger.info("Started %s (pid %d)", script, process.pid)
    return Child(script, process)


def child_failed(child: Child) -> None:
    if child_running(child):
        return
    code = child.process.poll()
    sys.exit(f"{child.name} exited with code {code} before the demo was ready.")


def wait_for_database(db_path: Path, store: Child) -> None:
    deadline = time.monotonic() + DB_WAIT_S
    while time.monotonic() < deadline:
        child_failed(store)
        if db_path.is_file():
            logger.info("Event database is ready: %s", db_path)
            return
        time.sleep(POLL_S)
    sys.exit(f"Timed out waiting for {db_path}")


def fetch(url: str) -> tuple[int, str] | None:
    try:
        with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as response:
            body = response.read().decode("utf-8", errors="replace")
            return int(response.status), body
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def wait_for_api(base_url: str, api: Child) -> None:
    deadline = time.monotonic() + API_WAIT_S
    dashboard = f"{base_url}/"
    cameras = f"{base_url}/cameras"
    while time.monotonic() < deadline:
        child_failed(api)
        home = fetch(dashboard)
        cameras_page = fetch(cameras)
        if (
            home is not None
            and cameras_page is not None
            and home[0] == 200
            and cameras_page[0] == 200
        ):
            logger.info("Dashboard and /cameras are responding.")
            return
        time.sleep(POLL_S)
    sys.exit(f"Timed out waiting for {dashboard} and {cameras}")


def process_tree(pid: int) -> list[psutil.Process]:
    """Return a process and its descendants. The venv python.exe stub has a child."""
    try:
        root = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return []
    processes = [root]
    try:
        processes.extend(root.children(recursive=True))
    except psutil.NoSuchProcess:
        pass
    return processes


def tree_running(pid: int) -> bool:
    for proc in process_tree(pid):
        try:
            if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            continue
    return False


def child_running(child: Child) -> bool:
    return child.process.poll() is None or tree_running(child.process.pid)


def stop_child(child: Child) -> None:
    pid = child.process.pid
    if not child_running(child):
        return
    logger.info("Stopping %s (pid %d)", child.name, pid)
    try:
        if sys.platform == "win32":
            child.process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            child.process.send_signal(signal.SIGINT)
    except OSError:
        pass
    deadline = time.monotonic() + STOP_WAIT_S
    while time.monotonic() < deadline:
        if not child_running(child):
            return
        time.sleep(POLL_S)
    for proc in process_tree(pid):
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(process_tree(pid), timeout=STOP_WAIT_S)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        child.process.wait(timeout=STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        child.process.kill()
        child.process.wait(timeout=STOP_WAIT_S)


def stop_children(children: list[Child]) -> None:
    for child in reversed(children):
        stop_child(child)


def wait_until_stopped(children: list[Child]) -> int:
    required = {child.name: child for child in children if child.name != "analyze_video.py"}
    pipeline = next(child for child in children if child.name == "analyze_video.py")
    pipeline_reported = False
    logger.info("Demo is running. Press Ctrl+C to stop.")
    while True:
        for child in required.values():
            if not child_running(child):
                logger.error("%s exited with code %s", child.name, child.process.poll())
                return 1
        code = pipeline.process.poll()
        if not child_running(pipeline) and not pipeline_reported:
            if code == 0:
                logger.info(
                    "The video pipeline finished. The dashboard stays up until Ctrl+C."
                )
            else:
                logger.error("analyze_video.py exited with code %s", code)
                return 1
            pipeline_reported = True
        time.sleep(POLL_S)


def run_demo(config_path: Path, config: PipelineConfig) -> int:
    children: list[Child] = []
    db_path = config.event_storage.db_path
    if not db_path.is_absolute():
        db_path = ROOT / db_path
    host = config.api.host
    port = config.api.port
    base_url = f"http://{host}:{port}"

    try:
        ensure_redis(config)
        if port_in_use(host, port):
            sys.exit(f"{base_url} is already in use. Stop that process, then retry.")

        store = start_script("store_events.py", config_path)
        children.append(store)
        wait_for_database(db_path, store)

        api = start_script("serve_api.py", config_path)
        children.append(api)
        wait_for_api(base_url, api)

        pipeline = start_script("analyze_video.py", config_path)
        children.append(pipeline)

        logger.info("Dashboard: %s/", base_url)
        return wait_until_stopped(children)
    except KeyboardInterrupt:
        logger.info("Stopping the demo.")
        return 0
    finally:
        stop_children(children)


def raise_keyboard_interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGINT, raise_keyboard_interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, raise_keyboard_interrupt)
    args = parse_args()
    config_path = resolve_config_path(args.config)
    config = load_config(config_path)
    raise SystemExit(run_demo(config_path, config))


if __name__ == "__main__":
    main()
