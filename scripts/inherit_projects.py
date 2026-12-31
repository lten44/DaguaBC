"""Offline, append-free inheritance of local DaguaBC ProjectStore directories.

Inputs must be quiescent. Original videos, export history, and the archival
dataset are referenced in place. Only the live projects.root_path changes.
No restore/retry ever overwrites a previous inheritance or edited database.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine" / "python"))
from basketball_engine.storage import ProjectStore
from basketball_engine.request_control import fingerprint

MARKER = ".daguabc-inherited-v1"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def regular(path):
    check(path.is_file() and path.resolve() == path.absolute(), f"Not a regular local file: {path}")
    return path


def digest(path):
    with regular(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def database(path):
    check(not any(path.parent.glob("project.db-*")), f"Close active project first: {path}")
    return closing(sqlite3.connect(regular(path).as_uri() + "?mode=ro&immutable=1", uri=True))


def quoted(name):
    return '"' + name.replace('"', '""') + '"'


def relocate(path, expected, target):
    # Changing the root is administrative, not a human edit. Suppress the
    # legacy audit trigger in this private copy for exactly one transaction.
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        root, = conn.execute("SELECT root_path FROM projects").fetchall()
        check(Path(root[0]) == expected, f"Source project was already moved: {expected}")
        triggers = conn.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger' AND tbl_name='projects'").fetchall()
        for name, sql in triggers:
            conn.execute("DROP TRIGGER " + quoted(name))
        conn.execute("UPDATE projects SET root_path=?", (str(target),))
        for name, sql in triggers:
            conn.execute(sql)


def compare(source, path, target):
    stats = {}
    with database(source) as a, database(path) as b:
        schema = "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
        check(list(a.execute(schema)) == list(b.execute(schema)), "Schema mismatch")
        for db in (a, b):
            check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "Database failed integrity_check")
            check(not db.execute("PRAGMA foreign_key_check").fetchone(), "Broken foreign key")
        for table, in a.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
            sql = f"SELECT rowid,* FROM {quoted(table)} ORDER BY rowid"
            rows = a.execute(sql)
            columns = [col[0] for col in rows.description][1:]
            count = 0
            for old, new in zip_longest(rows, b.execute(sql)):
                check(old is not None and new is not None, f"Row count mismatch: {table}")
                if table == "projects":
                    i = columns.index("root_path") + 1
                    old = (*old[:i], str(target), *old[i + 1:])
                check(old == new and all(type(x) is type(y) for x, y in zip(old, new)),
                      f"Field mismatch: {table} rowid={old[0]}")
                count += 1
            stats[table] = dict(rows=count, fields=columns)
        review_counts = dict(b.execute("SELECT status,count(*) FROM candidate_reviews GROUP BY status"))
        assigned = b.execute("SELECT count(*) FROM candidate_reviews WHERE player_id IS NOT NULL").fetchone()[0]
    return dict(tables=stats, statuses=review_counts, assigned=assigned)


def plans(project):
    folder = project / "artifacts" / "portrait_trial"
    if not folder.exists():
        return []
    check(folder.resolve() == folder, f"Linked portrait directory: {folder}")
    result = []
    for item in folder.iterdir():
        check(item.is_dir() and item.resolve() == item, f"Unexpected portrait item: {item}")
        plan = item / "plan.json"
        if plan.exists():
            result.append(regular(plan))
    return sorted(result)


def video_check(video, hash_media):
    p = Path(video["source_path"])
    state = "missing"
    if p.is_file():
        if p.stat().st_size != video["source_size_bytes"]:
            state = "size_mismatch"
        elif hash_media:
            state = "verified" if fingerprint(p) == video["source_fingerprint"] else "hash_mismatch"
        else:
            state = "not_hashed"
    return dict(path=str(p), expected=video["source_fingerprint"], state=state)


def inherit_one(source, dest, target, hash_media):
    origin = source / "project.db"
    db = dest / "project.db"
    sha = digest(origin)
    with database(origin) as conn:
        check(not conn.execute("SELECT 1 FROM jobs WHERE state NOT IN ('failed','cancelled','completed')").fetchone(),
              f"Unfinished jobs: {source}")
    dest.mkdir()
    shutil.copyfile(origin, db)
    check(digest(db) == sha, "Copy mismatch")
    relocate(db, source, target)
    portraits = {}
    for p in plans(source):
        rel = p.relative_to(source)
        output = dest / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, output)
        h = digest(p)
        check(digest(output) == h, f"Portrait mismatch: {p}")
        portraits[rel.as_posix()] = dict(status=json.loads(output.read_text("utf8"))["status"], sha256=h)
    for sub in ["artifacts/proxies", "artifacts/detections", "artifacts/review_clips", "artifacts/exports",
                "artifacts/previews", "logs", "telemetry_outbox"]:
        (dest / sub).mkdir(parents=True, exist_ok=True)
    store = ProjectStore(dest)
    ctx = store.context()
    check(Path(ctx["project"]["root_path"]) == target, "Stale project root")
    result = compare(origin, db, target)
    result.update(project_id=ctx["project"]["id"], visible=len(store.list_candidates()),
                  players=len(store.list_players()), portraits=portraits,
                  portrait_status=dict(Counter(item["status"] for item in portraits.values())),
                  source=str(source), target=str(target), original_sha256=sha, inherited_sha256=digest(db),
                  videos=[video_check(v, hash_media) for v in store.list_videos()])
    return result


def audit_samples(source):
    result = []
    for p in sorted((source / "迭代样本").glob("*/manifest.json")):
        manifest = json.loads(regular(p).read_text("utf-8-sig"))
        for rel, info in manifest["files"].items():
            file = p.parent / rel
            check(file.resolve().is_relative_to(p.parent) and digest(file) == info["sha256"],
                  f"Archived sample mismatch: {file}")
        result.append(dict(manifest=str(p), sha256=digest(p), verified_files=len(manifest["files"]),
                           counts=manifest["counts"]))
    return result


def write_json(p, obj):
    with p.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def inherit(source, target, *, hash_media=True):
    source = source.absolute()
    target = target.absolute()
    check(source.is_dir() and source.resolve() == source, "Expected a physical local source directory")
    check(not target.exists() and not target.is_symlink() and target.parent.resolve() == target.parent
          and not target.is_relative_to(source), f"Unsafe or existing destination: {target}")
    projects = sorted(p.parent for p in source.glob("*/project.db"))
    check(projects, "No projects found")
    samples = audit_samples(source)
    stage = target.with_name(f".{target.name}-{uuid4().hex}.partial")
    stage.mkdir()
    report = {}
    for p in projects:
        report[p.name] = inherit_one(p, stage / p.name, target / p.name, hash_media)
    for p in projects:
        r = report[p.name]
        with database(p / "project.db"):
            check(digest(p / "project.db") == r["original_sha256"], f"Source changed: {p}")
        check({s.relative_to(p).as_posix(): digest(s) for s in plans(p)}
              == {k: v["sha256"] for k, v in r["portraits"].items()}, f"Portrait changed: {p}")
    receipt = dict(version=1, created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                   projects=report, archives=samples, only_changed_column="projects.root_path",
                   preserved_references="Original media, historical job checkpoints and export records remain in place.")
    write_json(stage / "inheritance.json", receipt)
    write_json(stage / MARKER, {"version": 1, "projects": list(report)})
    check(not target.exists(), "Destination appeared during inheritance")
    stage.rename(target)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    results = inherit(args.source, args.target)
    for name, row in results["projects"].items():
        print(name, row["visible"], row["players"], row["portrait_status"], [v["state"] for v in row["videos"]])
    print(args.target / "inheritance.json")
