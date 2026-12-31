import 'dart:io';

import 'package:file_selector/file_selector.dart';
import 'package:flutter/material.dart';

import 'features/experimental/hoop_overlay_preview_app.dart';

/// Optional preview executable target. The normal DaguaBC app never imports
/// this entry point. No project root, receipt, or media is opened on startup.
void main() {
  runApp(const HoopOverlayPreviewApp(pickReceipt: _pickNativeReceipt));
}

Future<String?> _pickNativeReceipt() async {
  final selected = await openFile(
    acceptedTypeGroups: const [
      XTypeGroup(label: 'DaguaBC P2 JSON 回执', extensions: ['json']),
    ],
  );
  return selected == null ? null : readHoopPreviewLocalFile(selected.path);
}

/// Reads an explicitly selected JSON receipt without following source hints.
Future<String> readHoopPreviewLocalFile(String path) async {
  // The native picker is the only input authority. Do not interpret embedded
  // paths, source identities, URLs, or detector metadata as a file request.
  _requireLocalReceiptPath(path);
  final requested = File(path);
  if (await FileSystemEntity.type(requested.path, followLinks: false) !=
      FileSystemEntityType.file) {
    throw const FormatException('请选择普通 JSON 文件');
  }
  final resolved = await requested.resolveSymbolicLinks();
  _requireLocalReceiptPath(resolved);
  final file = File(resolved);
  if (await file.length() > hoopPreviewReceiptByteLimit) {
    throw const FormatException('JSON 回执超过读取上限');
  }
  // Both a streamed byte cap and a range limit protect against a file changing
  // after the length probe. A capped read can never handle more data silently.
  return readHoopPreviewReceipt(
    file.openRead(0, hoopPreviewReceiptByteLimit + 1),
  );
}

void _requireLocalReceiptPath(String path) {
  if (!path.toLowerCase().endsWith('.json') ||
      path.contains('\x00') ||
      path.contains('\n') ||
      path.contains('\r')) {
    throw const FormatException('请选择本地 JSON 文件');
  }
  if (Platform.isWindows) {
    // Do not follow UNC, device namespace, or alternate data stream requests.
    if (!RegExp(r'^[A-Za-z]:[\\/]').hasMatch(path) ||
        path.substring(2).contains(':')) {
      throw const FormatException('不读取共享 UNC 或设备路径');
    }
  } else if (!path.startsWith('/') || path.startsWith('//')) {
    throw const FormatException('请选择普通本机路径');
  }
}
