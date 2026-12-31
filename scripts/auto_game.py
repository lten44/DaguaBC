"""Local desktop bridge. Start with the existing bundled Python using -I -B -u -X utf8."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import queue
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"engine/python"), str(ROOT/"src"), str(ROOT/"scripts")]
RUNTIME = Path(sys.executable).resolve().parents[1]
os.environ["BHE_RUNTIME_ROOT"] = str(RUNTIME)
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from basketball_engine.adapters.analysis import PipelineCancelled
from basketball_engine.auto_game.media import InputError
from basketball_engine.auto_game.review import encode
from basketball_engine.auto_game.worker import Worker
from rc1_models import resolve_models


def serve(worker):
    wire = sys.stdout

    def send(uid, **payload):
        wire.write(encode(dict(id=uid, **payload))+"\n")
        wire.flush()

    inbox = queue.Queue(maxsize=16)
    active = None
    lock = threading.Lock()

    def read():
        nonlocal active
        try:
            for line in sys.stdin:
                try:
                    obj = json.loads(line) if len(line) <= 262144 else None
                except ValueError:
                    obj = None
                if not isinstance(obj, dict) or type(obj.get("id")) is not int:
                    inbox.put({"id": -1, "command": "invalid"})
                elif obj.get("command") == "cancel":
                    with lock:
                        if active == obj["id"]:
                            worker.interrupted.set()
                else:
                    inbox.put(obj)
        finally:
            inbox.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    while (request := inbox.get()) is not None:
        with lock:
            worker.interrupted.clear()
            active = uid = request["id"]
        worker.sink = lambda item: send(uid, **item)
        try:
            # Some ORT versions print execution-provider fallback messages.
            # Only this worker thread sends JSON, through the original stream.
            with redirect_stdout(sys.stderr):
                result = worker.handle(request)
            send(uid, result=result)
        except PipelineCancelled:
            send(uid, cancelled=True, error="分析已停止，之前保存的记录仍可打开。")
        except InputError as exc:
            send(uid, error=str(exc))
        except Exception as exc:
            print(f"auto_game {request.get('command')} {type(exc).__name__}", file=sys.stderr, flush=True)
            send(uid, error=f"本次操作未完成（{type(exc).__name__}）。请检查源文件、模型或输出位置。")
        finally:
            with lock:
                active = None


def main():
    parser = argparse.ArgumentParser(description="DaguaBC 本机自动识别开发入口")
    parser.add_argument("--server", action="store_true", required=True)
    parser.add_argument("--test-records", help="Isolated record key used by the desktop acceptance tests")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--shooter-review", action="store_const", dest="note_mode", const="shooter")
    modes.add_argument("--challenge-review", action="store_const", dest="note_mode", const="challenge")
    parser.set_defaults(note_mode="outcome")
    args = parser.parse_args()
    requested = os.environ.get("DAGUABC_FRAME_QUEUE")
    if requested and ("outcome" if requested == "1" else requested) != args.note_mode:
        parser.error("This desktop build does not support the selected annotation queue")
    os.chdir(ROOT)
    storage = ROOT/".tooling/auto-game/sessions"
    if os.environ.get("DAGUABC_DEC09_EXTRA") == "1":
        if requested != "1" or args.test_records is not None:
            parser.error("Use the dedicated December 9 outcome review launcher")
        storage = storage/"dec09-extra"
    if os.environ.get("DAGUABC_FIELD_REVIEW") == "1":
        if (requested not in (None, "", "1") or args.test_records is not None
                or args.note_mode != "outcome" or os.environ.get("DAGUABC_DEC09_EXTRA") == "1"):
            parser.error("Use the field review launcher without another record queue")
        storage = ROOT/".tooling/auto-game/sessions/field-review"
    net_review = os.environ.get("DAGUABC_NET_REVIEW")
    if net_review in ("1", "questions"):
        if (requested not in (None, "", "1") or args.test_records is not None
                or args.note_mode != "outcome" or storage != ROOT/".tooling/auto-game/sessions"):
            parser.error("Use the net review launcher without another record queue")
        storage = storage/"net-review"
        if net_review == "questions":
            if requested != "1":
                parser.error("Use the dedicated net questions frame launcher")
            storage = storage/"questions"
    if args.test_records is not None:
        key = args.test_records
        if not 1 <= len(key) <= 48 or not key.isascii() or not key.isalnum():
            parser.error("Invalid test record key")
        storage = ROOT/".tooling/auto-game/temp"/f"session-{key}"
    service = Worker(RUNTIME, storage, None, note_mode=args.note_mode, model_picker=resolve_models)
    try:
        serve(service)
    finally:
        service.close()


if __name__ == "__main__":
    main()
