import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:media_kit/media_kit.dart';
import 'package:media_kit_video/media_kit_video.dart';

import '../../core/app_log.dart';
import '../../core/player_audio_settings.dart';
import 'auto_game_source.dart';

String clipTime(int ms, {bool precise = true}) {
  String two(int n) => n.toString().padLeft(2, '0');
  final whole = ms ~/ 1000;
  final sec = two(whole % 60);
  final min = two((whole ~/ 60) % 60);
  final hour = whole >= 3600 ? '${whole ~/ 3600}:' : '';
  final decimal = precise ? '.${(ms % 1000).toString().padLeft(3, '0')}' : '';
  return '$hour$min:$sec$decimal';
}

int readTime(String value) {
  final fields = value.trim().split(':');
  if (fields.isEmpty || fields.length > 3) {
    throw const FormatException('请输入分秒或秒数');
  }
  var seconds = 0.0;
  for (var i = 0; i < fields.length; i++) {
    final part = double.tryParse(fields[i]);
    if (part == null ||
        !part.isFinite ||
        part < 0 ||
        (i != 0 && part >= 60) ||
        (i != fields.length - 1 && part != part.roundToDouble())) {
      throw const FormatException('时间格式要像 01:23.500');
    }
    seconds = seconds * 60 + part;
  }
  return (seconds * 1000).round();
}

class FrameMark {
  const FrameMark(
    this.bounds,
    this.label,
    this.color, {
    this.dashed = false,
    this.circle = false,
  });
  final List<double> bounds;
  final String label;
  final Color color;
  final bool dashed;
  final bool circle;
}

class FrameSurface extends StatelessWidget {
  const FrameSurface({
    super.key,
    required this.width,
    required this.height,
    required this.bytes,
    required this.marks,
    this.tap,
  });
  final int width, height;
  final Uint8List bytes;
  final List<FrameMark> marks;
  final void Function(Offset)? tap;
  @override
  Widget build(BuildContext context) {
    return ColoredBox(
      color: const Color(0xff091018),
      child: Center(
        child: AspectRatio(
          aspectRatio: width / height,
          child: LayoutBuilder(
            builder: (context, size) => MouseRegion(
              cursor: tap == null
                  ? SystemMouseCursors.basic
                  : SystemMouseCursors.precise,
              child: GestureDetector(
                onTapDown: tap == null
                    ? null
                    : (e) => tap!(
                        Offset(
                          e.localPosition.dx / size.maxWidth,
                          e.localPosition.dy / size.maxHeight,
                        ),
                      ),
                child: CustomPaint(
                  foregroundPainter: _Marks(width, height, marks),
                  child: Image.memory(
                    bytes,
                    fit: BoxFit.fill,
                    filterQuality: FilterQuality.medium,
                    excludeFromSemantics: true,
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _Marks extends CustomPainter {
  _Marks(this.width, this.height, this.marks);
  final int width, height;
  final List<FrameMark> marks;
  @override
  void paint(Canvas canvas, Size size) {
    canvas.clipRect(Offset.zero & size);
    final ink = Paint()..style = PaintingStyle.stroke;
    for (final m in marks) {
      final b = m.bounds;
      if (b.length != 4) continue;
      final rect = Rect.fromLTRB(
        b[0] * size.width / width,
        b[1] * size.height / height,
        b[2] * size.width / width,
        b[3] * size.height / height,
      );
      ink
        ..color = m.color
        ..strokeWidth = m.dashed ? 1.5 : 2.6;
      if (m.circle) {
        final ring = rect.inflate(3);
        canvas.drawOval(
          ring,
          Paint()
            ..color = Colors.black54
            ..strokeWidth = 4.5
            ..style = PaintingStyle.stroke,
        );
        canvas.drawOval(ring, ink);
      } else if (m.dashed) {
        for (final metric in (Path()..addRect(rect)).computeMetrics()) {
          for (var d = 0.0; d < metric.length; d += 11) {
            canvas.drawPath(metric.extractPath(d, d + 6), ink);
          }
        }
      } else {
        canvas.drawRect(
          rect.inflate(2),
          Paint()
            ..color = Colors.black54
            ..strokeWidth = 1.6
            ..style = PaintingStyle.stroke,
        );
        canvas.drawRect(rect, ink);
      }
      if (m.label.isEmpty) continue;
      final text = TextPainter(
        text: TextSpan(
          text: m.label,
          style: const TextStyle(
            fontSize: 12,
            fontWeight: FontWeight.w700,
            color: Color(0xff111822),
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final dx = rect.left
          .clamp(0.0, math.max(0.0, size.width - text.width - 14))
          .toDouble();
      final dy = rect.top > 26 ? rect.top - 24 : rect.bottom + 3;
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(dx, dy, text.width + 14, 22),
          const Radius.circular(5),
        ),
        Paint()..color = m.color,
      );
      text.paint(canvas, Offset(dx + 7, dy + 2.5));
      text.dispose();
    }
  }

  @override
  bool shouldRepaint(_Marks old) => true;
}

typedef SourceCut = ({int start, int end});

/// Merge only the playback ranges. Two close shots remain separate in review.
void addSourceCut(List<SourceCut> ranges, SourceCut cut) {
  if (cut.start < 0 ||
      cut.end <= cut.start ||
      (ranges.isNotEmpty && cut.start < ranges.last.start)) {
    throw const FormatException('原片区间无效');
  }
  if (ranges.isNotEmpty && cut.start <= ranges.last.end) {
    final last = ranges.removeLast();
    ranges.add((start: last.start, end: math.max(cut.end, last.end)));
  } else {
    ranges.add(cut);
  }
}

enum PlaybackTick { waiting, inside, advance, finished, invalid }

PlaybackTick playbackTick({
  required int start,
  required int? end,
  required int position,
  required bool entered,
  required bool hasNext,
}) {
  if (position < start - 120) {
    return entered ? PlaybackTick.invalid : PlaybackTick.waiting;
  }
  if (end == null || position < end) return PlaybackTick.inside;
  if (!entered) return PlaybackTick.invalid;
  return hasNext ? PlaybackTick.advance : PlaybackTick.finished;
}

/// Calling seek as soon as open(play: false) returns can silently play
/// from zero. Wait for this player's paused source and a completed seek.
/// Read the native clock after the command rather than a cached stream value.
Future<bool> seekPausedSource(
  Player player,
  int start,
  int? end,
  bool Function() current,
) async {
  final native = player.platform;
  if (native is! NativePlayer) throw UnsupportedError('需要本机播放器');
  final watch = Stopwatch()..start();
  Future<bool> ready(bool afterSeek) async {
    while (current()) {
      if (watch.elapsed > const Duration(seconds: 9)) {
        throw TimeoutException('定位原片超时');
      }
      final paused = await native.getProperty('pause') == 'yes';
      if (paused &&
          await native.getProperty('seekable') == 'yes' &&
          (double.tryParse(await native.getProperty('duration')) ?? 0) > 0 &&
          await native.getProperty('seeking') == 'no') {
        if (!afterSeek) return current();
        final position = double.tryParse(await native.getProperty('time-pos'));
        if (position != null &&
            position.isFinite &&
            (position * 1000 - start).abs() <= 120 &&
            (end == null || position * 1000 < end) &&
            (int.tryParse(await native.getProperty('video-params/w')) ?? 0) >
                0 &&
            await native.getProperty('seeking') == 'no') {
          return current();
        }
      }
      await Future<void>.delayed(const Duration(milliseconds: 24));
    }
    return false;
  }

  if (!await ready(false)) return false;
  await player
      .seek(Duration(milliseconds: start))
      .timeout(const Duration(seconds: 6));
  return ready(true);
}

class PlayWindow extends StatefulWidget {
  const PlayWindow({
    super.key,
    required this.path,
    required this.start,
    this.end,
    this.centers,
    this.ratio,
    this.cuts,
    this.stamp,
    this.sourceId,
    this.closeInline,
  }) : assert(cuts == null || centers == null);
  final List<SourceCut>? cuts;
  final (int, int)? stamp;
  final String? sourceId;
  final VoidCallback? closeInline;
  final String path;
  final int start;
  final int? end;
  final List<double>? centers;
  final double? ratio;
  @override
  State<PlayWindow> createState() => _PlayState();
}

class _PlayState extends State<PlayWindow> {
  late final player = Player();
  late final controller = VideoController(player);
  StreamSubscription<Duration>? clock;
  StreamSubscription<String>? errors;
  Timer? guard;
  int position = 0;
  bool done = false, seeking = true, entered = false;
  int index = 0, generation = 0;
  bool checkingDecoder = false;
  int get start => widget.cuts?[index].start ?? widget.start;
  int? get end => widget.cuts?[index].end ?? widget.end;
  int get count => widget.cuts?.length ?? 1;
  String? error;

  @override
  void initState() {
    super.initState();
    errors = player.stream.error.listen((detail) {
      // mpv's auto probe may fail before its software decoder produces a frame.
      if (Platform.isWindows &&
          detail.trim() == 'Failed to allocate AVHWDeviceContext.') {
        if (!checkingDecoder) unawaited(_verifyDecoder());
        return;
      }
      _fail('无法播放此片段，请检查本机解码支持。');
    });
    unawaited(_open());
  }

  Future<void> _verifyDecoder() async {
    checkingDecoder = true;
    appLog('warn', 'playback', '硬件解码设备不可用，等待播放器回退并验证首帧');
    try {
      await controller.waitUntilFirstFrameRendered.timeout(const Duration(seconds: 8));
      if (mounted && error == null) appLog('info', 'playback', '回退后已渲染首帧');
    } on Object {
      _fail('硬件解码不可用，备用解码也未能显示画面。');
    }
  }

  void _fail(String message) {
    if (!mounted || error != null) return;
    appLog('warn', 'playback', message);
    generation++;
    guard?.cancel();
    setState(() {
      done = true;
      seeking = false;
      error = message;
    });
    unawaited(player.pause());
  }

  Future<bool> _sameSource() async {
    final stamp = widget.stamp;
    if (stamp == null) return true;
    if (!await matchesPlaybackSource(widget.path, stamp, widget.sourceId)) {
      _fail('无法核对原片，已停止播放。');
      return false;
    }
    return mounted;
  }

  void _watch() {
    guard?.cancel();
    if (end == null) return;
    final remaining = (end! - position).clamp(0, 2000);
    guard = Timer(Duration(milliseconds: remaining + 250), () {
      if (mounted && player.state.playing && !seeking && !done) {
        _fail('未收到有效播放位置，已停止播放。');
      }
    });
  }

  Future<void> _open() async {
    try {
      if (!await _sameSource() || !mounted) return;
      final native = player.platform;
      if (Platform.isWindows && native is NativePlayer) {
        await native.setProperty('cache-on-disk', 'no');
        if (!mounted) return;
      }
      if (Platform.environment['DAGUABC_MUTE'] == '1') {
        await player.setVolume(0);
        if (!mounted) return;
      } else if (playerAudioSettings.loaded) {
        await player.setVolume(playerAudioSettings.effectiveVolume.toDouble());
        if (!mounted) return;
      }
      await player
          .open(Media(File(widget.path).uri.toString()), play: false)
          .timeout(const Duration(seconds: 10));
      if (!mounted) return;
      clock = player.stream.position.listen((p) {
        if (!mounted || seeking || done) return;
        final ms = p.inMilliseconds;
        switch (playbackTick(
          start: start,
          end: end,
          position: ms,
          entered: entered,
          hasNext: index + 1 < count,
        )) {
          case PlaybackTick.waiting:
            return;
          case PlaybackTick.invalid:
            _fail('播放位置越出片段，已停止。');
            return;
          case PlaybackTick.inside:
            if (!entered && widget.cuts != null) {
              appLog('info', 'playback', '集锦 ${index + 1}/$count position=$ms start=$start end=$end');
            }
            entered = true;
            setState(() => position = ms);
            _watch();
          case PlaybackTick.advance:
            unawaited(_jump(index + 1));
          case PlaybackTick.finished:
            guard?.cancel();
            setState(() {
              done = true;
              position = end!;
            });
            unawaited(player.pause());
        }
      });
      await _jump(0, opening: true);
    } on Object {
      _fail('无法打开本机录像。');
    }
  }

  Future<void> _again() => _jump(0);

  Future<void> _jump(int target, {bool opening = false}) async {
    if ((seeking && !opening) || !mounted || error != null) return;
    final request = ++generation;
    bool current() => mounted && request == generation && error == null;
    guard?.cancel();
    setState(() {
      seeking = true;
      entered = false;
      done = false;
      index = target;
    });
    try {
      await player.pause();
      if (!current() || !await _sameSource()) return;
      final positioned = await seekPausedSource(
        player,
        start,
        end,
        current,
      ).timeout(const Duration(seconds: 10));
      if (!positioned || !await _sameSource() || !current()) return;
      setState(() {
        position = start;
        seeking = false;
      });
      _watch();
      await player.play();
    } on Object {
      _fail('无法定位此原片区间。');
    }
  }

  @override
  void dispose() {
    generation++;
    guard?.cancel();
    unawaited(clock?.cancel());
    unawaited(errors?.cancel());
    unawaited(player.dispose());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    Widget video = Video(controller: controller, controls: NoVideoControls);
    final centers = widget.centers;
    if (centers != null && centers.isNotEmpty && widget.ratio != null) {
      final t = ((position - widget.start) / 100).clamp(
        0.0,
        centers.length - 1.0,
      );
      final center =
          centers[t.floor()] * (1 - t % 1) + centers[t.ceil()] * (t % 1);
      final ratio = widget.ratio!;
      final source = video;
      video = Center(
        child: AspectRatio(
          aspectRatio: 9 / 16,
          child: LayoutBuilder(
            builder: (_, box) {
              final w = box.maxHeight * ratio;
              final left = (box.maxWidth / 2 - center * w)
                  .clamp(math.min(0.0, box.maxWidth - w), 0.0)
                  .toDouble();
              return ClipRect(
                child: Stack(
                  children: [
                    Positioned(
                      left: left,
                      top: 0,
                      width: w,
                      height: box.maxHeight,
                      child: source,
                    ),
                  ],
                ),
              );
            },
          ),
        ),
      );
    }
    video = Stack(
      fit: StackFit.expand,
      children: [
        video,
        if (seeking)
          const ColoredBox(
            color: Color(0xff101720),
            child: Center(child: CircularProgressIndicator()),
          ),
      ],
    );
    final content = Column(
      children: [
        Expanded(child: error == null ? video : Center(child: Text(error!))),
        Row(
          children: [
            IconButton(
              tooltip: '播放或暂停',
              onPressed: seeking || error != null
                  ? null
                  : () async {
                      if (done) {
                        await (index + 1 < count ? _jump(index + 1) : _again());
                        return;
                      }
                      _watch();
                      await player.playOrPause();
                    },
              icon: const Icon(Icons.play_arrow_rounded),
            ),
            IconButton(
              tooltip: '从头播放',
              onPressed: seeking || error != null ? null : _again,
              icon: const Icon(Icons.replay_rounded),
            ),
            if (count > 1) ...[
              IconButton(
                tooltip: '上一段',
                onPressed: seeking || index == 0
                    ? null
                    : () => _jump(index - 1),
                icon: const Icon(Icons.skip_previous_rounded),
              ),
              Text('${index + 1} / $count'),
              IconButton(
                tooltip: '下一段',
                onPressed: seeking || index + 1 >= count
                    ? null
                    : () => _jump(index + 1),
                icon: const Icon(Icons.skip_next_rounded),
              ),
            ],
            Text(clipTime(position)),
            const Spacer(),
            TextButton(
              onPressed: widget.closeInline ?? () => Navigator.pop(context),
              child: const Text('返回'),
            ),
          ],
        ),
      ],
    );
    if (widget.closeInline != null) return content;
    return Dialog(
      backgroundColor: const Color(0xff101720),
      child: SizedBox(width: 980, height: 650, child: content),
    );
  }
}
