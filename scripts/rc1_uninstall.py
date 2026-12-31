"""Opt-in uninstall for the current user's reproducible model cache only."""
import hashlib
import os
import stat
import sys
from pathlib import Path

KNOWN = {
    "bball_model.onnx": (12093036, "ec5c9f7da3812726d1d8c60700d31b86fb2d66cf96ba9f60d84ec99e9ca89333"),
    "yolox_nano.onnx": (3659407, "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"),
    "bball_model.pt": (6251993, "40f3e596652a427ba290b3f72384e49aed12caf1a8ae41beaef4a8fffcf09fa3"),
}


def ordinary(path):
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("redirected path")
    return st


def clear(local):
    if not local.is_absolute() or local.drive.startswith(chr(92)*2) or ".." in local.parts:
        return False
    root = local / "DaguaBC"
    ok = True
    try:
        for parent in reversed((root, *root.parents)):
            ordinary(parent)
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False
    for folder, names in (("models", KNOWN), ("logs", ("engine.log", "engine.log.1"))):
        directory = root / folder
        try:
            ordinary(directory)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            ok = False
            continue
        for name in names:
            path = directory / name
            try:
                before = ordinary(path)
                if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                    ok = False
                    continue
                if name in KNOWN:
                    size, digest = KNOWN[name]
                    if before.st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                        ok = False
                        continue
                ordinary(root)
                ordinary(directory)
                after = ordinary(path)
                if not os.path.samestat(before, after) or after.st_nlink != 1 or after.st_mtime_ns != before.st_mtime_ns:
                    ok = False
                    continue
                path.unlink()
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                ok = False
    for folder in (root / "models", root / "logs", root):
        try:
            ordinary(root)
            ordinary(folder)
            if not any(folder.iterdir()):
                folder.rmdir()
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            ok = False
    return ok


if __name__ == "__main__":
    if sys.argv[1:] != ["--confirmed"] or not os.environ.get("LOCALAPPDATA"):
        sys.exit(2)
    sys.exit(0 if clear(Path(os.environ["LOCALAPPDATA"])) else 1)
