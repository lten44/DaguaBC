"""Offline desktop model picker. Never interpret a selected file as a model before pinning it."""
from __future__ import annotations

import hashlib
import lzma
import time
import urllib.request
from http.client import HTTPException
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from basketball_engine.auto_game.media import InputError
from basketball_engine.auto_game.vision import BALL_HASH, PLAYER_HASH


# Keys are shared with the desktop 'models' response. Never infer model type from
# a user-supplied filename, or load untrusted pickle/ONNX data to inspect metadata.
MODELS = {
    "ball": ("bball_model.onnx", 12_093_036, BALL_HASH),
    "person": ("yolox_nano.onnx", 3_659_407, PLAYER_HASH),
    "pt": ("bball_model.pt", 6_251_993, "40f3e596652a427ba290b3f72384e49aed12caf1a8ae41beaef4a8fffcf09fa3"),
}


def _local(p: Path) -> bool:
    return (p.is_absolute() and not str(p).startswith(("\\\\", "//"))
            and ":" not in str(p)[len(p.drive):] and p.resolve() == p)


def _matches(p: Path, size: int, expected: str) -> bool:
    try:
        if not _local(p) or not p.is_file() or p.stat().st_size != size:
            return False
        with p.open("rb") as f:
            return hashlib.sha256(f.read(size + 1)).hexdigest() == expected
    except (OSError, RuntimeError, ValueError):
        return False


# Fixed, public v0.3.1 solid LZMA2 archive. No execution or general archive extraction.
BALL_URL = "https://github.com/lten44/DaguaBC/releases/download/v0.3.1/DaguaBC-0.3.1-Windows-x64-Setup.exe"
PREFIX = 154265605
PREFIX_HASH = "9f3a594cdc4e3344db0623a2ea740b1a74733efd98015283242c9b1f6b829530"


def _extract(stream):
    deadline = time.monotonic() + 180
    with NamedTemporaryFile() as tmp:
        digest = hashlib.sha256()
        remaining = PREFIX
        while remaining:
            b = stream.read(min(262144, remaining))
            if not b or time.monotonic() > deadline:
                raise InputError("下载超时或文件不完整，请重试或选择本地模型。")
            tmp.write(b)
            digest.update(b)
            remaining -= len(b)
        if digest.hexdigest() != PREFIX_HASH:
            raise InputError("发布包校验失败，请使用官方 0.3.1 Windows x64 安装包或篮球 ONNX。")
        tmp.seek(911365)
        decoder = lzma.LZMADecompressor(format=lzma.FORMAT_RAW,
            filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 8388608}])
        skip = 412288954
        size = MODELS["ball"][1]
        output = bytearray()
        while len(output) < size:
            chunk = tmp.read(262144) if decoder.needs_input else b""
            if decoder.eof or (not chunk and decoder.needs_input):
                raise InputError("发布包中未找到完整模型。")
            block = decoder.decompress(chunk, max_length=1048576)
            output.extend(block[skip:skip + size - len(output)])
            skip = max(0, skip - len(block))
        return output


def _download(cache):
    request = urllib.request.Request(BALL_URL, headers={"Range": f"bytes=0-{PREFIX - 1}"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            if not response.geturl().startswith("https://") or response.status not in (200, 206):
                raise InputError("发布包地址无效，请选择本地文件。")
            data = _extract(response)
    except (OSError, HTTPException, lzma.LZMAError) as exc:
        raise InputError("下载失败，请检查网络和临时空间，或从 GitHub 的 lten44/DaguaBC 发布页下载 0.3.1 Windows 安装包后直接选择，无需运行。") from exc
    _save(cache, MODELS["ball"], data)


def _import(source: str, cache: Path) -> None:
    if not isinstance(source, str) or not source or "\0" in source:
        raise InputError("请选择本机已有的模型文件。")
    try:
        p = Path(source)
        if not _local(p) or not p.is_file():
            raise InputError("请选择本机已有的模型文件，不支持网络路径或链接。")
        size = p.stat().st_size
        if p.suffix.lower() == ".exe" and size == 383920533:
            match = MODELS["ball"]
            with p.open("rb") as f:
                data = _extract(f)
        else:
            match = next((spec for spec in MODELS.values() if size == spec[1]), None)
            if not match:
                raise InputError("模型大小不符，请选择完整的篮球或人物模型文件。")
            with p.open("rb") as f:
                data = f.read(size + 1)
    except (OSError, RuntimeError) as exc:
        raise InputError("无法读取所选模型，请检查文件位置与权限。") from exc
    _save(cache, match, data)


def _save(cache, match, data):
    name, size, expected = match
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise InputError("模型校验失败，请选择对应版本的原始文件。现有模型未更改。")
    dest = cache / name
    try:
        if not _local(dest):
            raise InputError("模型缓存必须位于本机，不能使用链接。")
        if _matches(dest, size, expected):
            return
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix=".partial", delete=False) as f:
            temp = Path(f.name)
        try:
            temp.write_bytes(data)
            if not _matches(temp, size, expected):
                raise InputError("模型写入后校验失败，现有模型未更改。")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    except (OSError, RuntimeError) as exc:
        raise InputError("无法保存模型，请检查磁盘空间和缓存目录权限。") from exc


def resolve_models(runtime: Path, source: str | None = None, *, download=False) -> dict[str, Path | None]:
    local = os.environ.get("LOCALAPPDATA")
    cache = (Path(local) if local else Path.home() / ".cache") / "DaguaBC" / "models"
    if download:
        _download(cache)
    elif source is not None:
        _import(source, cache)
    return {key: next((p for p in (cache / name, runtime / "models" / name)
                       if _matches(p, size, expected)), None)
            for key, (name, size, expected) in MODELS.items()}

