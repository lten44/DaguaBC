"""Resolve verified user-imported basketball weights for the legacy editor."""
import hashlib
import os
from pathlib import Path


def basketball_path(default: Path) -> Path:
    if default.is_file() or default.name != "bball_model.pt":
        return default
    local = os.environ.get("LOCALAPPDATA")
    cache = (Path(local) if local else Path.home() / ".cache") / "DaguaBC" / "models"
    model = cache / default.name
    if not model.is_file():
        return default
    for path, size, digest in (
        (model, 6251993, "40f3e596652a427ba290b3f72384e49aed12caf1a8ae41beaef4a8fffcf09fa3"),
        (model.with_suffix(".onnx"), 12093036, "ec5c9f7da3812726d1d8c60700d31b86fb2d66cf96ba9f60d84ec99e9ca89333"),
    ):
        if path != model and not path.exists():
            continue
        if path.resolve() != path or path.stat().st_size != size:
            return default
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                return default
    return model

