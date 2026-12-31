import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:ffi/ffi.dart';
import 'package:file_selector/file_selector.dart';
import 'package:flutter/material.dart';

import 'features/experimental/development_event_audit_app.dart';
import 'features/experimental/development_event_audit_model.dart';

typedef ReadPinnedAuditBytes = Future<Uint8List> Function(String absolutePath);

/// Alternate developer target. The normal app and the packaged synthetic
/// demo do not import it. Starting it never opens a file automatically.
void main(List<String> args) => runApp(buildDevelopmentEventAuditEntry(args));

/// The native runner passes its exact argv here. Both flags must be present
/// and independent of the file content. Injection is for headless tests only.
Widget buildDevelopmentEventAuditEntry(
  List<String> args, {
  PickDevelopmentAudit pick = _pickAuditJson,
  ReadPinnedAuditBytes readPinnedBytes = _readDevelopmentAuditLocalBytes,
}) {
  if (args.isEmpty) return DevelopmentEventAuditApp(pick: pick);
  try {
    final pin = _PinnedLaunch.parse(args);
    return DevelopmentEventAuditApp.pinned(
      load: () => pin.load(readPinnedBytes),
    );
  } on FormatException {
    return const DevelopmentEventAuditApp.invalidStartup();
  }
}

final class _PinnedLaunch {
  const _PinnedLaunch._(this.path, this.digest);
  final String path;
  final String digest;

  static _PinnedLaunch parse(List<String> args) {
    if (args.length != 4 ||
        args[0] != '--development-replay-receipt' ||
        args[2] != '--receipt-sha256' ||
        args[1].length > 259 ||
        RegExp(r'^[a-f0-9]{64}$').stringMatch(args[3]) != args[3]) {
      throw const FormatException('invalid replay startup flags');
    }
    return _PinnedLaunch._(_ordinaryWindowsAuditPath(args[1]), args[3]);
  }

  Future<ArchiveReplayAudit> load(ReadPinnedAuditBytes read) async {
    final bytes = await read(path);
    if (bytes.isEmpty ||
        bytes.length > developmentAuditMaxBytes ||
        sha256.convert(bytes).toString() != digest) {
      throw const FormatException('pinned development receipt differs');
    }
    // Hash and parse the *same* bytes. No second read or path from JSON.
    final parsed = EventAuditDocument.parse(const Utf8Decoder().convert(bytes));
    if (parsed is! ArchiveReplayAudit || !parsed.fromArchive) {
      throw const FormatException('pinned startup requires archived replay');
    }
    return parsed;
  }
}

Future<String?> _pickAuditJson() async {
  if (!Platform.isWindows) return null;
  final selected = await openFile(
    acceptedTypeGroups: const [
      XTypeGroup(label: 'DaguaBC 开发案例 JSON', extensions: ['json']),
    ],
  );
  return selected == null ? null : readDevelopmentAuditLocalJson(selected.path);
}

Future<String> readDevelopmentAuditLocalJson(String path) async =>
    const Utf8Decoder().convert(await _readDevelopmentAuditLocalBytes(path));

Future<Uint8List> _readDevelopmentAuditLocalBytes(String path) async {
  final canonical = _fixedDriveOrdinaryFile(path);
  final requested = File(canonical);
  final resolved = await requested.resolveSymbolicLinks();
  _fixedDriveOrdinaryFile(resolved);
  if (canonical.toLowerCase() != resolved.toLowerCase()) {
    throw const FormatException('redirected development-case selection');
  }
  final file = File(resolved);
  if (await file.length() > developmentAuditMaxBytes) {
    throw const FormatException('development-case file exceeds cap');
  }
  final bytes = BytesBuilder(copy: true);
  await for (final chunk in file.openRead(0, developmentAuditMaxBytes + 1)) {
    if (chunk.length > developmentAuditMaxBytes - bytes.length) {
      throw const FormatException('development-case file exceeds cap');
    }
    bytes.add(chunk);
  }
  if (bytes.isEmpty) throw const FormatException('empty development case');
  return bytes.takeBytes();
}

typedef _WinNative = Uint32 Function(Pointer<Utf16>);
typedef _WinDart = int Function(Pointer<Utf16>);

/// Lexical preflight only: no filesystem or drive access at startup.
String _ordinaryWindowsAuditPath(String path) {
  final normal = path.replaceAll('/', r'\');
  if (RegExp(r'^[A-Za-z]:\\').stringMatch(normal) == null ||
      !normal.toLowerCase().endsWith('.json') ||
      RegExp(r'[\x00-\x1f:*?<>|"]').hasMatch(normal.substring(3))) {
    throw const FormatException('expected ordinary fixed-volume JSON');
  }
  for (final part in normal.substring(3).split(r'\')) {
    final deviceStem = part.split('.').first.trimRight().toUpperCase();
    final reservedDevice = RegExp(
      r'^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])$',
    ).hasMatch(deviceStem);
    if (part.isEmpty ||
        part.endsWith('.') ||
        part.endsWith(' ') ||
        reservedDevice) {
      throw const FormatException('not an ordinary local path');
    }
  }
  return normal;
}

String _fixedDriveOrdinaryFile(String path) {
  if (!Platform.isWindows) {
    throw const FormatException('development audit is a Windows local view');
  }
  final normal = _ordinaryWindowsAuditPath(path);
  final root = normal.substring(0, 3);
  final kernel = DynamicLibrary.open('kernel32.dll');
  final driveType = kernel.lookupFunction<_WinNative, _WinDart>(
    'GetDriveTypeW',
  );
  final attributes = kernel.lookupFunction<_WinNative, _WinDart>(
    'GetFileAttributesW',
  );
  if (_withUtf16(root, driveType) != 3) {
    throw const FormatException('not a fixed local volume');
  }
  final parts = normal.substring(3).split(r'\');
  var current = root.substring(0, 2);
  for (var i = 0; i < parts.length; i++) {
    current = '$current\\${parts[i]}';
    final flags = _withUtf16(current, attributes);
    final directory = (flags & 0x10) != 0;
    if (flags == 0xffffffff ||
        (flags & 0x400) != 0 ||
        directory != (i + 1 < parts.length)) {
      throw const FormatException('invalid development-case file or redirect');
    }
  }
  return normal;
}

int _withUtf16(String text, _WinDart operation) {
  final ptr = text.toNativeUtf16(allocator: calloc);
  try {
    return operation(ptr);
  } finally {
    calloc.free(ptr);
  }
}
