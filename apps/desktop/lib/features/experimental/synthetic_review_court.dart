import 'dart:convert';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:crypto/crypto.dart';

import 'hoop_candidate_overlay.dart';

/// Immutable recipe for an intentionally artificial 320x180 basketball court.
/// Its digest was calculated by an independent generator at authoring time.
/// No runtime paths, source clips, model, decoder or authorization tokens.
abstract final class SyntheticReviewCourt {
  static const width = 320;
  static const height = 180;
  static const _pixelsSha =
      '1a6b647fd9188154473fee8d4bb17889026c636fdd34b46ad146d95290325b09';
  static const _receiptSha =
      '1107cd41e630802c537e8e34de74f83058fa74335e99f8c6204d1e356c5df698';
  static const _receipt =
      r'{"schema":"daguabc.hoop_candidates.report.v1","scope":"shadow_only","mode":"all_hoops_v1","origin":"synthetic","scan_id":"local-synthetic-court-v1","source":{"source_id":"source-1a6b647fd9188154473fee8d","revision_sha256":"1a6b647fd9188154473fee8d4bb17889026c636fdd34b46ad146d95290325b09","stream_index":0,"width":320,"height":180,"viewport_xyxy":[0,0,320,180],"time_base":[1,90000],"pts_kind":"synthetic_pts","pts_origin_ticks":0,"coordinate_space":"unrotated_full_decoded_raster_square_pixels"},"frames":[{"frame_id":"f-0-000000","presentation_index":0,"pts_ticks":0,"observation":"observed","boxes":[{"id":"sample-main","xyxy":[57,79,93,106],"confidence":0.92,"role":"competition","hoop_id":"demo-main","lock":{"hoop_id":"demo-main","role":"competition"}},{"id":"sample-aux","xyxy":[230,73,267,101],"confidence":0.9,"role":"auxiliary","hoop_id":"demo-aux","lock":{"hoop_id":"demo-aux","role":"auxiliary"}},{"id":"sample-unknown","xyxy":[170,63,194,89],"confidence":0.81,"role":"unknown","hoop_id":null,"lock":null,"association_ambiguous":true}]},{"frame_id":"f-0-000001","presentation_index":1,"pts_ticks":3240000,"observation":"not_sampled","boxes":[]}]}';

  static const HoopFrameKey pinnedFrame = (
    sourceRevision: _pixelsSha,
    streamIndex: 0,
    frameId: 'f-0-000000',
    presentationIndex: 0,
    ptsTicks: 0,
  );

  static HoopOverlayDocument document() {
    if (sha256.convert(utf8.encode(_receipt)).toString() != _receiptSha) {
      throw const FormatException('synthetic receipt hash mismatch');
    }
    final doc = HoopOverlayDocument.fromJson(_receipt, optedIn: true);
    if (!matches(doc, 0)) {
      throw const FormatException('synthetic frame pin mismatch');
    }
    return doc;
  }

  static bool matches(HoopOverlayDocument doc, int frameIndex) =>
      doc.synthetic &&
      doc.displayCalibrated &&
      doc.sourceSize == const ui.Size(320, 180) &&
      doc.observedViewport == const ui.Rect.fromLTWH(0, 0, 320, 180) &&
      doc.timeBase == (numerator: 1, denominator: 90000) &&
      frameIndex == 0 &&
      doc.frames.isNotEmpty &&
      doc.frames.first.key == pinnedFrame &&
      doc.frames.first.observation == HoopObservation.observed;

  static bool isPinnedRaster(Uint8List pixels) =>
      pixels.lengthInBytes == width * height * 4 &&
      sha256.convert(pixels).toString() == _pixelsSha;

  /// Generates only in RAM. No JPEG/PNG or actual footage exists here.
  static Uint8List generatedPixels() {
    final bytes = Uint8List(width * height * 4);
    var i = 0;
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        final rgb = _rgb(x, y);
        bytes[i++] = rgb >> 16;
        bytes[i++] = (rgb >> 8) & 255;
        bytes[i++] = rgb & 255;
        bytes[i++] = 255;
      }
    }
    return bytes;
  }

  static int _pack(int r, int g, int b) => (r << 16) | (g << 8) | b;
  static bool _in(int value, int start, int end) =>
      value >= start && value < end;

  static int _rgb(int x, int y) {
    var color = 0;
    if (y < 108) {
      final band = y ~/ 9;
      color = _pack(13 + band, 24 + band, 39 + band);
      if (_in(y, 34, 72) && x % 40 < 2) color = 0x283a4d;
      if (_in(y, 68, 70)) color = 0x2c3e53;
    } else {
      final band = (y - 108) ~/ 4;
      color = ((x ~/ 20) % 2 == 0)
          ? _pack(68 + band, 48 + band, 43 + band ~/ 2)
          : _pack(75 + band, 51 + band, 44 + band ~/ 2);
      if (y == 108 ||
          y == 109 ||
          y == 164 ||
          y == 165 ||
          (_in(y, 120, 166) &&
              (x == 58 ||
                  x == 59 ||
                  x == 261 ||
                  x == 262 ||
                  ((x - 159).abs() < 2 && y >= 136)))) {
        color = 0xa6895d;
      }
    }
    if ((_in(x, 73, 77) && _in(y, 76, 118)) ||
        (_in(x, 244, 247) && _in(y, 72, 112)) ||
        (_in(x, 179, 182) && _in(y, 60, 102))) {
      color = 0x76888f;
    }
    if ((_in(x, 61, 89) && _in(y, 82, 94)) ||
        (_in(x, 233, 263) && _in(y, 76, 88)) ||
        (_in(x, 174, 189) && _in(y, 68, 78))) {
      color = 0xbcd0d1;
    }
    if ((_in(x, 67, 84) && _in(y, 96, 99)) ||
        (_in(x, 238, 256) && _in(y, 90, 93)) ||
        (_in(x, 177, 188) && _in(y, 79, 82))) {
      color = 0xec9b50;
    }
    return color;
  }

  static Future<ui.Image> verifiedStill(
    HoopOverlayDocument doc,
    int frameIndex,
  ) async {
    if (!matches(doc, frameIndex)) {
      throw const FormatException('synthetic frame is not pinned');
    }
    final bytes = generatedPixels();
    if (!isPinnedRaster(bytes)) {
      throw const FormatException('synthetic rgba hash mismatch');
    }
    final buffer = await ui.ImmutableBuffer.fromUint8List(bytes);
    try {
      final descriptor = ui.ImageDescriptor.raw(
        buffer,
        width: width,
        height: height,
        pixelFormat: ui.PixelFormat.rgba8888,
      );
      try {
        final codec = await descriptor.instantiateCodec();
        try {
          final frame = await codec.getNextFrame();
          return frame.image;
        } finally {
          codec.dispose();
        }
      } finally {
        descriptor.dispose();
      }
    } finally {
      buffer.dispose();
    }
  }
}
