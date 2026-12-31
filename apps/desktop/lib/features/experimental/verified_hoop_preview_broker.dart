import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:crypto/crypto.dart';

import 'hoop_candidate_overlay.dart';

const hoopBrokerSchema = 'daguabc.preview-frame-png-pipe.v1';
const hoopBrokerPixelSpace = 'unrotated_full_decoded_raster_square_pixels';
const _magic = 'DAGUAPV1';
const _maxHeader = 4096;
const _maxPng = 32 * 1024 * 1024;
const _maxInt = 9007199254740991;
final _sha = RegExp(r'^[a-f0-9]{64}$');
final _id = RegExp(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,75}$');
final _receipt = RegExp(r'^capture-[a-f0-9]{32}$');
final _version = RegExp(r'^[A-Za-z0-9_.+~-]{1,150}$');
const _keys = {
  'schema',
  'receipt_id',
  'source_id',
  'source_sha256',
  'stream_index',
  'time_base',
  'pts_ticks',
  'frame_id',
  'presentation_index',
  'camera_segment_id',
  'width_px',
  'height_px',
  'coordinate_space',
  'bgr_sha256',
  'png_sha256',
  'png_bytes',
  'synthetic_fixture',
  'display_calibrated',
  'bundled_version',
  'ffmpeg_sha256',
  'ffprobe_sha256',
};

/// Supplied by an independently trusted host run; never parsed from the
/// selected preview JSON or from an untrusted pipe header.
final class HoopPngFramePins {
  HoopPngFramePins({
    required this.receiptId,
    required this.sourceId,
    required this.frame,
    required this.timeBase,
    required this.cameraSegmentId,
    required this.width,
    required this.height,
    required this.expectedBgrSha256,
    required this.bundledVersion,
    required this.ffmpegSha256,
    required this.ffprobeSha256,
    required this.syntheticFixture,
  }) {
    _check(_matches(_receipt, receiptId));
    _check(_matches(_sha, frame.sourceRevision));
    _check(sourceId == 'source-${frame.sourceRevision.substring(0, 24)}');
    _check(_matches(_id, frame.frameId) && _matches(_id, cameraSegmentId));
    _check(frame.streamIndex >= 0 && frame.streamIndex <= 1023);
    _check(frame.presentationIndex >= 0 && frame.presentationIndex <= 4799);
    _check(
      frame.frameId ==
          'f-${frame.streamIndex}-${frame.presentationIndex.toString().padLeft(6, '0')}',
    );
    _check(frame.ptsTicks >= -_maxInt && frame.ptsTicks <= _maxInt);
    _check(
      timeBase.numerator >= 1 &&
          timeBase.numerator <= 1000000000 &&
          timeBase.denominator >= 1 &&
          timeBase.denominator <= 1000000000,
    );
    _check(
      width >= 1 &&
          height >= 1 &&
          width <= 4096 &&
          height <= 4096 &&
          width * height <= 4096 * 2304,
    );
    _check(
      _matches(_sha, expectedBgrSha256) &&
          _matches(_sha, ffmpegSha256) &&
          _matches(_sha, ffprobeSha256) &&
          _matches(_version, bundledVersion),
    );
  }

  final String receiptId;
  final String sourceId;
  final HoopFrameKey frame;
  final ({int numerator, int denominator}) timeBase;
  final String cameraSegmentId;
  final int width;
  final int height;
  final String expectedBgrSha256;
  final String bundledVersion;
  final String ffmpegSha256;
  final String ffprobeSha256;
  final bool syntheticFixture;

  bool matches(HoopOverlayDocument document, HoopOverlayFrame selected) {
    return document.displayCalibrated &&
        document.sourceSize.width == width &&
        document.sourceSize.height == height &&
        document.observedViewport == (ui.Offset.zero & document.sourceSize) &&
        document.timeBase == timeBase &&
        document.synthetic == syntheticFixture &&
        selected.key == frame &&
        selected.observation == HoopObservation.observed;
  }
}

/// Pins the whole UTF-8 display document as well as every exact image anchor.
/// A user-selected JSON with matching frame names is NOT an authorization.
final class HoopPngTrustedLaunch {
  factory HoopPngTrustedLaunch({
    required String pythonExe,
    required String workingDirectory,
    required String receiptPath,
    required String videoPath,
    required String ffmpegExe,
    required String ffprobeExe,
    required String displayJsonUtf8Sha256,
    required Iterable<HoopPngFramePins> frames,
  }) {
    for (final path in [
      pythonExe,
      workingDirectory,
      receiptPath,
      videoPath,
      ffmpegExe,
      ffprobeExe,
    ]) {
      _check(_localAbsolute(path));
    }
    if (Platform.isWindows) {
      for (final exe in [pythonExe, ffmpegExe, ffprobeExe]) {
        _check(exe.toLowerCase().endsWith('.exe'));
      }
    }
    _check(receiptPath.toLowerCase().endsWith('.json'));
    _check(
      videoPath.toLowerCase().endsWith('.mp4') ||
          videoPath.toLowerCase().endsWith('.mov'),
    );
    _check(_matches(_sha, displayJsonUtf8Sha256));
    final bound = <HoopFrameKey, HoopPngFramePins>{};
    HoopPngFramePins? first;
    for (final pins in frames) {
      if (first != null) {
        _check(
          first.receiptId == pins.receiptId &&
              first.sourceId == pins.sourceId &&
              first.frame.sourceRevision == pins.frame.sourceRevision &&
              first.frame.streamIndex == pins.frame.streamIndex &&
              first.cameraSegmentId == pins.cameraSegmentId &&
              first.timeBase == pins.timeBase &&
              first.width == pins.width &&
              first.height == pins.height &&
              first.syntheticFixture == pins.syntheticFixture &&
              first.bundledVersion == pins.bundledVersion &&
              first.ffmpegSha256 == pins.ffmpegSha256 &&
              first.ffprobeSha256 == pins.ffprobeSha256,
        );
      }
      _check(bound.length < 12 && !bound.containsKey(pins.frame));
      first ??= pins;
      bound[pins.frame] = pins;
    }
    _check(bound.isNotEmpty);
    return HoopPngTrustedLaunch._(
      pythonExe,
      workingDirectory,
      receiptPath,
      videoPath,
      ffmpegExe,
      ffprobeExe,
      displayJsonUtf8Sha256,
      Map.unmodifiable(bound),
    );
  }

  const HoopPngTrustedLaunch._(
    this.pythonExe,
    this.workingDirectory,
    this.receiptPath,
    this.videoPath,
    this.ffmpegExe,
    this.ffprobeExe,
    this.displayJsonUtf8Sha256,
    this.frames,
  );
  final String pythonExe, workingDirectory, receiptPath, videoPath;
  final String ffmpegExe, ffprobeExe, displayJsonUtf8Sha256;
  final Map<HoopFrameKey, HoopPngFramePins> frames;

  bool permitsDocument(String text) =>
      sha256.convert(utf8.encode(text)).toString() == displayJsonUtf8Sha256;

  List<String> argumentsFor(HoopPngFramePins selected) {
    _check(identical(frames[selected.frame], selected));
    return List.unmodifiable([
      '-B',
      '-m',
      'p2.preview_frame_broker',
      '--experimental-local-verified-png-v1',
      '--video',
      videoPath,
      '--receipt',
      receiptPath,
      '--expected-receipt-id',
      selected.receiptId,
      '--expected-source-sha256',
      selected.frame.sourceRevision,
      '--expected-bgr-sha256',
      selected.expectedBgrSha256,
      '--frame-id',
      selected.frame.frameId,
      '--expected-segment-id',
      selected.cameraSegmentId,
      '--ffmpeg',
      ffmpegExe,
      '--ffprobe',
      ffprobeExe,
      if (selected.syntheticFixture) '--verify-synthetic-test-fixture',
    ]);
  }
}

final class HoopPreviewCancelled implements Exception {
  const HoopPreviewCancelled();
}

final class HoopPreviewCancellation {
  final _completion = Completer<void>();
  bool get isCancelled => _completion.isCompleted;
  Future<void> get cancelled => _completion.future;

  void cancel() {
    if (!isCancelled) _completion.complete();
  }

  void check() {
    if (isCancelled) throw const HoopPreviewCancelled();
  }
}

/// Raw UI image retained privately in RAM. Ownership transfers to the caller.
final class VerifiedHoopPreviewRaster {
  const VerifiedHoopPreviewRaster._(this.pins, this.image);
  final HoopPngFramePins pins;
  final ui.Image image;

  void dispose() => image.dispose();
}

typedef HoopPreviewBroker =
    Future<VerifiedHoopPreviewRaster> Function(
      HoopPngTrustedLaunch launch,
      HoopPngFramePins selected,
      HoopPreviewCancellation cancellation,
    );

/// Trusted local one-shot process; no shell, inherited Python path or logging.
/// Stderr is counted and discarded. A nonzero exit never produces an image.
Future<VerifiedHoopPreviewRaster> runHoopPreviewBroker(
  HoopPngTrustedLaunch launch,
  HoopPngFramePins selected,
  HoopPreviewCancellation cancellation,
) async {
  cancellation.check();
  final arguments = launch.argumentsFor(selected);
  final timeout = Timer(const Duration(seconds: 75), cancellation.cancel);
  Process? process;
  var complete = false;
  VerifiedHoopPreviewRaster? raster;
  try {
    final sysRoot = Platform.environment['SystemRoot'];
    final child = await Process.start(
      launch.pythonExe,
      arguments,
      workingDirectory: launch.workingDirectory,
      runInShell: false,
      environment: {
        if (sysRoot != null) 'SystemRoot': sysRoot,
        'PYTHONNOUSERSITE': '1',
        'PYTHONUTF8': '1',
        'PYTHONDONTWRITEBYTECODE': '1',
      },
      includeParentEnvironment: false,
    );
    process = child;
    cancellation.check();
    unawaited(
      cancellation.cancelled.then((_) {
        if (!complete) child.kill();
      }),
    );
    unawaited(child.stdin.close().then<void>((_) {}, onError: (Object _) {}));

    // This future has an observer immediately; a failed startup must not make
    // stderr an unhandled asynchronous error or echo paths.
    final diagnostics = child.stderr
        .fold<int>(0, (total, chunk) {
          final seen = total + chunk.length;
          if (seen > 16 * 1024) {
            child.kill();
            return 16 * 1024 + 1;
          }
          return seen;
        })
        .then<bool>((size) => size <= 16 * 1024, onError: (Object _) => false);
    final exit = Future.wait<Object>([
      child.exitCode,
      diagnostics,
    ]).then<int>((result) => result[1] == true ? result[0] as int : 125);
    raster = await readHoopPreviewPipe(
      stdout: child.stdout,
      result: exit,
      pins: selected,
      cancellation: cancellation,
    );
    cancellation.check();
    complete = true;
    return raster;
  } finally {
    timeout.cancel();
    if (!complete) {
      process?.kill();
      raster?.dispose();
    }
  }
}

/// Checks framing, metadata, EOF, process exit, PNG structure/digest and the
/// actual decoded pixels before constructing even a temporary UI backdrop.
Future<VerifiedHoopPreviewRaster> readHoopPreviewPipe({
  required Stream<List<int>> stdout,
  required Future<int> result,
  required HoopPngFramePins pins,
  required HoopPreviewCancellation cancellation,
}) async {
  cancellation.check();
  final reader = _PipeReader(stdout);
  final exitCode = result.then<int>(
    (value) => value,
    onError: (Object _) => 125,
  );
  var ended = false;
  unawaited(
    cancellation.cancelled.then((_) {
      if (!ended) unawaited(reader.close().catchError((Object _) {}));
    }),
  );

  late final Uint8List png;
  late final Map<String, Object?> header;
  try {
    final prefix = await reader.exact(12);
    _check(ascii.decode(prefix.sublist(0, 8), allowInvalid: true) == _magic);
    final headerLength = ByteData.sublistView(prefix).getUint32(8);
    _check(headerLength > 0 && headerLength <= _maxHeader);
    header = _readHeader(await reader.exact(headerLength));
    _verifyHeader(header, pins);
    final pngLength = header['png_bytes'] as int;
    png = await reader.exact(pngLength);
    _check(await reader.atEnd());
    cancellation.check();
    _check(
      await Future.any([
            exitCode,
            cancellation.cancelled.then(
              (_) => throw const HoopPreviewCancelled(),
            ),
          ]) ==
          0,
    );
  } finally {
    ended = true;
    await reader.close();
  }

  cancellation.check();
  _check(sha256.convert(png).toString() == header['png_sha256']);
  _inspectPng(png, pins.width, pins.height);
  final codec = await ui.instantiateImageCodec(png, allowUpscaling: false);
  ui.Image? image;
  var transferred = false;
  try {
    cancellation.check();
    image = (await codec.getNextFrame()).image;
    _check(
      codec.frameCount == 1 &&
          image.width == pins.width &&
          image.height == pins.height,
    );
    final rgba = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
    cancellation.check();
    _check(rgba != null && rgba.lengthInBytes == pins.width * pins.height * 4);
    final bytes = rgba!.buffer.asUint8List(
      rgba.offsetInBytes,
      rgba.lengthInBytes,
    );
    final bgr = Uint8List(pins.width * pins.height * 3);
    for (var i = 0, k = 0; i < bytes.length; i += 4, k += 3) {
      _check(bytes[i + 3] == 255);
      bgr[k] = bytes[i + 2];
      bgr[k + 1] = bytes[i + 1];
      bgr[k + 2] = bytes[i];
    }
    _check(sha256.convert(bgr).toString() == pins.expectedBgrSha256);
    cancellation.check();
    transferred = true;
    return VerifiedHoopPreviewRaster._(pins, image);
  } finally {
    codec.dispose();
    if (!transferred) image?.dispose();
  }
}

final class _PipeReader {
  _PipeReader(Stream<List<int>> source) : _iterator = StreamIterator(source);

  final StreamIterator<List<int>> _iterator;
  List<int> _current = const [];
  int _index = 0;
  Future<void>? _closed;

  Future<bool> _fill() async {
    if (_index < _current.length) return true;
    while (await _iterator.moveNext()) {
      _current = _iterator.current;
      _index = 0;
      if (_current.isNotEmpty) return true;
    }
    return false;
  }

  Future<Uint8List> exact(int count) async {
    final result = Uint8List(count);
    for (var offset = 0; offset < count;) {
      _check(await _fill());
      final available = _current.length - _index;
      final n = available > count - offset ? count - offset : available;
      result.setRange(offset, offset + n, _current, _index);
      _index += n;
      offset += n;
    }
    return result;
  }

  Future<bool> atEnd() async => !(await _fill());

  Future<void> close() => _closed ??= _iterator.cancel();
}

Map<String, Object?> _readHeader(Uint8List bytes) {
  final text = const Utf8Decoder().convert(bytes);
  final Object? object = jsonDecode(text);
  _check(object is Map<String, Object?>);
  final row = object as Map<String, Object?>;
  _check(row.length == _keys.length && row.keys.every(_keys.contains));
  // The broker emits compact JSON with simple ASCII metadata. Re-encode
  // without sorting to accept any field order but reject alternate spellings,
  // external whitespace and repeated keys lost by jsonDecode.
  _check(jsonEncode(row) == text);
  return row;
}

void _verifyHeader(Map<String, Object?> h, HoopPngFramePins pins) {
  final timeBase = h['time_base'];
  bool integer(String key, int value) => h[key] is int && h[key] == value;
  _check(
    h['schema'] == hoopBrokerSchema &&
        h['receipt_id'] == pins.receiptId &&
        h['source_id'] == pins.sourceId &&
        h['source_sha256'] == pins.frame.sourceRevision &&
        integer('stream_index', pins.frame.streamIndex) &&
        timeBase is List &&
        timeBase.length == 2 &&
        timeBase[0] is int &&
        timeBase[0] == pins.timeBase.numerator &&
        timeBase[1] is int &&
        timeBase[1] == pins.timeBase.denominator &&
        integer('pts_ticks', pins.frame.ptsTicks) &&
        h['frame_id'] == pins.frame.frameId &&
        integer('presentation_index', pins.frame.presentationIndex) &&
        h['camera_segment_id'] == pins.cameraSegmentId &&
        integer('width_px', pins.width) &&
        integer('height_px', pins.height) &&
        h['coordinate_space'] == hoopBrokerPixelSpace &&
        h['bgr_sha256'] == pins.expectedBgrSha256 &&
        h['synthetic_fixture'] == pins.syntheticFixture &&
        h['display_calibrated'] == true &&
        h['bundled_version'] == pins.bundledVersion &&
        h['ffmpeg_sha256'] == pins.ffmpegSha256 &&
        h['ffprobe_sha256'] == pins.ffprobeSha256 &&
        h['png_sha256'] is String &&
        _matches(_sha, h['png_sha256']! as String) &&
        h['png_bytes'] is int &&
        (h['png_bytes']! as int) > 0 &&
        (h['png_bytes']! as int) <= _maxPng,
  );
}

const _pngSignature = [137, 80, 78, 71, 13, 10, 26, 10];
final _crcTable = List<int>.generate(256, (initial) {
  var c = initial;
  for (var i = 0; i < 8; i++) {
    c = (c & 1) == 1 ? (c >>> 1) ^ 0xedb88320 : c >>> 1;
  }
  return c;
});

void _inspectPng(Uint8List data, int width, int height) {
  _check(data.length >= 57);
  for (var i = 0; i < 8; i++) {
    _check(data[i] == _pngSignature[i]);
  }
  final view = ByteData.sublistView(data);
  var offset = 8;
  final chunks = ['IHDR', 'IDAT', 'IEND'].map(ascii.encode);
  for (final type in chunks) {
    _check(offset + 12 <= data.length);
    final length = view.getUint32(offset);
    final body = offset + 8;
    final crcStart = body + length;
    _check(crcStart + 4 <= data.length);
    for (var i = 0; i < 4; i++) {
      _check(data[offset + 4 + i] == type[i]);
    }
    if (offset == 8) {
      _check(
        length == 13 &&
            view.getUint32(body) == width &&
            view.getUint32(body + 4) == height,
      );
      _check(
        data[body + 8] == 8 &&
            data[body + 9] == 2 &&
            data[body + 10] == 0 &&
            data[body + 11] == 0 &&
            data[body + 12] == 0,
      );
    } else if (type[1] == 68) {
      _check(length > 0);
    } else {
      _check(length == 0);
    }
    var crc = 0xffffffff;
    for (var i = offset + 4; i < crcStart; i++) {
      crc = _crcTable[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
    }
    _check((crc ^ 0xffffffff) == view.getUint32(crcStart));
    offset = crcStart + 4;
  }
  _check(offset == data.length);
}

void _check(bool valid) {
  if (!valid) throw const FormatException('invalid verified PNG envelope');
}

bool _matches(RegExp re, String input) => re.stringMatch(input) == input;

bool _localAbsolute(String path) {
  if (path.isEmpty || path.contains(RegExp(r'[\x00-\x1f]'))) return false;
  if (Platform.isWindows) {
    return RegExp(r'^[A-Za-z]:[\\/]').hasMatch(path) &&
        !path.substring(2).contains(':');
  }
  return path.startsWith('/') && !path.startsWith('//');
}
