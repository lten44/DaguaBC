import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart';

/// Windows File.stat and File.lastModified can truncate to the whole second.
/// Read the timestamp and the object identity on a single local file handle.
/// No write access, directory opens, reparse traversal or exclusive sharing.
typedef PlaybackFile = ({int size, int modified, String? sourceId});

Future<PlaybackFile?> playbackFile(String path) async {
  if (Platform.isWindows) return _windowsFile(path);
  final file = await File(path).stat();
  if (file.type != FileSystemEntityType.file) return null;
  return (
    size: file.size,
    modified: file.modified.millisecondsSinceEpoch,
    sourceId: null,
  );
}

Future<bool> matchesPlaybackSource(
  String path,
  (int, int) stamp,
  String? sourceId,
) async {
  final file = await playbackFile(path);
  return file != null &&
      file.size == stamp.$1 &&
      (file.modified - stamp.$2).abs() <= 1 &&
      (sourceId == null || file.sourceId == sourceId);
}

// BY_HANDLE_FILE_INFORMATION (13 DWORDs). Windows FILETIME is two
// DWORDs, including on 64-bit builds. Preserve the native 4-byte alignment.
final class _Information extends Struct {
  @Uint32()
  external int attributes;
  @Array(4)
  external Array<Uint32> createdAndAccessed;
  @Uint32()
  external int writeLow;
  @Uint32()
  external int writeHigh;
  @Uint32()
  external int volume;
  @Uint32()
  external int sizeHigh;
  @Uint32()
  external int sizeLow;
  @Uint32()
  external int links;
  @Uint32()
  external int indexHigh;
  @Uint32()
  external int indexLow;
}

final _kernel = DynamicLibrary.open('kernel32.dll');
final _openFile = _kernel
    .lookupFunction<
      IntPtr Function(
        Pointer<Utf16>,
        Uint32,
        Uint32,
        Pointer<Void>,
        Uint32,
        Uint32,
        IntPtr,
      ),
      int Function(Pointer<Utf16>, int, int, Pointer<Void>, int, int, int)
    >('CreateFileW');
final _info = _kernel
    .lookupFunction<
      Int32 Function(IntPtr, Pointer<_Information>),
      int Function(int, Pointer<_Information>)
    >('GetFileInformationByHandle');
final _close = _kernel
    .lookupFunction<Int32 Function(IntPtr), int Function(int)>('CloseHandle');

PlaybackFile? _windowsFile(String path) {
  // The local worker supplies a resolved, absolute drive path.
  if (!RegExp(r'^[A-Za-z]:\\').hasMatch(path) || path.contains('\x00')) {
    return null;
  }
  return using<PlaybackFile?>((arena) {
    const readAttributes = 0x80,
        shareAll = 7,
        openExisting = 3,
        openReparsePoint = 0x00200000;
    final name = (r'\\?\' + path).toNativeUtf16(allocator: arena);
    final handle = _openFile(
      name,
      readAttributes,
      shareAll,
      nullptr,
      openExisting,
      openReparsePoint,
      0,
    );
    if (handle == -1) return null;
    try {
      final p = arena<_Information>();
      if (_info(handle, p) == 0) return null;
      final data = p.ref;
      const directory = 0x10, reparse = 0x400;
      if ((data.attributes & (directory | reparse)) != 0) return null;
      const epoch = 116444736000000000;
      final ticks = ((data.writeHigh << 32) | data.writeLow) - epoch;
      String hex(int x) => x.toRadixString(16).padLeft(8, '0');
      final identity =
          hex(data.volume) + hex(data.indexHigh) + hex(data.indexLow);
      return (
        size: (data.sizeHigh << 32) | data.sizeLow,
        modified: (ticks - ticks % 10000) ~/ 10000,
        sourceId: '$identity-$ticks',
      );
    } finally {
      _close(handle);
    }
  });
}
