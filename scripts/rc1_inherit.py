"""Register a verified working library or migrate a quiescent legacy library."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / ".tooling" / "auto-game"
sys.path[:0] = [str(HERE), str(BASE / "runtime" / "engine" / "python")]
from inherit_projects import MARKER, check, database, inherit, regular


def validate(work):
    check(work.is_dir() and work.resolve() == work, f"请选择未链接的本机目录：{work}")
    manifest = json.loads(regular(work / MARKER).read_text("utf-8"))
    check(isinstance(manifest, dict) and manifest.get("version") == 1,
          "无法识别此继承库版本")
    names = manifest.get("projects")
    check(isinstance(names, list) and names and all(
        isinstance(n, str) and n not in ("", ".", "..") and not set(n) & set("/\\:")
        for n in names), "继承库工程目录记录无效")
    check(len(names) == len(set(map(os.path.normcase, names))), "继承记录中有重复工程")
    warnings = []
    for name in names:
        path = work / name
        db = regular(path / "project.db")
        check(db.stat().st_nlink == 1, f"为保护原始数据，不允许使用硬链接数据库：{db}")
        with database(db) as con:
            check(con.execute("PRAGMA quick_check").fetchall() == [("ok",)], f"数据库检查未通过：{db}")
            roots = con.execute("SELECT root_path FROM projects").fetchall()
            check(len(roots) == 1 and Path(roots[0][0]) == path, f"工程路径与记录不一致：{path}")
            for src, size, mtime in con.execute(
                    "SELECT source_path, source_size_bytes, source_mtime_ns FROM videos"):
                try:
                    st = Path(src).stat()
                except OSError:
                    warnings.append(f"原片无法访问：{src}")
                else:
                    if st.st_size != size or st.st_mtime_ns != mtime:
                        warnings.append(f"原片属性有变化：{src}")
    return len(names), warnings


def register(source, target=None, *, base=BASE):
    source = source.absolute()
    check(source.is_dir() and source.resolve() == source, f"请选择实际库目录：{source}")
    check(not base.is_relative_to(source) and not source.is_relative_to(base),
          "工程库必须与程序运行目录分开存放")
    check(base.is_dir() and base.resolve() == base, f"运行目录无效：{base}")
    config = base / "inherited-projects.txt"
    if config.exists():
        regular(config)
    if target is None and (source / MARKER).exists():
        work = source
    else:
        work = target.absolute() if target else source.with_name(source.name + "-1.0继承")
        check(not work.is_relative_to(base) and not base.is_relative_to(work),
              "工作库必须与程序运行目录分开存放")
        check(not work.exists(), f"不会覆盖已有目录，请直接选择已继承的工作库或另选新目录：{work}")
        # Keep media in place. Size and nanosecond timestamps are checked below.
        inherit(source, work, hash_media=False)
    count, warnings = validate(work)
    if not config.exists() or Path(config.read_text("utf-8-sig").strip()) != work:
        if config.exists():
            backup = config.with_name(f"inherited-projects-{uuid4().hex}.bak")
            shutil.copyfile(config, backup)
            print(f"原配置已备份到 {backup}")
        pending = config.with_name(f"inherited-projects-{uuid4().hex}.tmp")
        with pending.open("x", encoding="utf-8") as f:
            f.write(str(work))
        pending.replace(config)
    return work, count, warnings


def choose_library():
    import ctypes as c
    from ctypes import wintypes as w

    class BrowseInfo(c.Structure):
        _fields_ = [("owner", w.HWND), ("root", c.c_void_p), ("display", w.LPWSTR),
                    ("title", w.LPCWSTR), ("flags", w.UINT), ("callback", c.c_void_p),
                    ("param", w.LPARAM), ("image", c.c_int)]

    ole = c.OleDLL("ole32")
    shell = c.WinDLL("shell32")
    shell.SHBrowseForFolderW.restype = c.c_void_p
    # Filesystem folders only, modern dialog, editable path, no new-folder button.
    info = BrowseInfo(title="请先关闭旧版，再选择工程库。首次接入会在旁边另建工作库，原片留在原地。",
                      flags=0x01 | 0x50 | 0x200)
    ole.OleInitialize(None)
    try:
        item = shell.SHBrowseForFolderW(c.byref(info))
        if not item:
            return None
        try:
            path = c.create_unicode_buffer(32768)
            if not shell.SHGetPathFromIDListEx(c.c_void_p(item), path, len(path), 0) or not path.value:
                raise ValueError("无法读取工程库路径，请选择本机文件夹")
            return Path(path.value)
        finally:
            c.windll.ole32.CoTaskMemFree(c.c_void_p(item))
    finally:
        c.windll.ole32.OleUninitialize()


def main():
    interactive = sys.argv[1:] == ["--choose"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path, nargs="?")
    try:
        if interactive:
            source = choose_library()
            if source is None:
                return 0
            work, count, warnings = register(source, None)
        else:
            args = parser.parse_args()
            work, count, warnings = register(args.source, args.target)
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        print(f"未切换旧工程库，请先关闭正在编辑的工程并核对目录。{exc}", file=sys.stderr)
        if interactive:
            input("按回车关闭。 ")
        return 1
    print(f"已接入 {count} 个工程：{work}")
    for warning in warnings:
        print(f"注意：{warning}。工程记录保留，不会自动替换原片。")
    if interactive:
        input("请重开 DaguaBC，在「继续剪辑」查看旧工程。按回车关闭。 ")
    return 0


if __name__ == "__main__":
    sys.exit(main())

