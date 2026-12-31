part of 'auto_game_studio.dart';

/// One immutable, post-verification playlist. Playback may outlive the
/// analysis overlay, so it owns its source stamp and never reads new cuts.
class BasketPlaylist {
  BasketPlaylist._(
    this.path,
    this.cuts,
    this.stamp,
    this.sourceId,
    this.selected,
    this.includesPrefix,
    this.checkReasons,
    this.checkCuts,
    this.clock,
    this.quickCuts,
  );
  final String path;
  final List<SourceCut> cuts;
  final (int, int) stamp;
  final bool selected;
  final bool includesPrefix;
  final Map<String, String> checkReasons;
  // The playlist can merge overlapping cuts. One-event playback must keep
  // the original boundaries, including cuts at a reviewed event or a phase.
  final Map<String, SourceCut> checkCuts;
  final (int, int, int) clock;
  final List<SourceCut> quickCuts;
  final String? sourceId;

  /// A chronological, rim-only preview. It leaves every cue, including the
  /// longer tail needed for a lost lock, in the original review.
  // A clean game (or the last extra just reviewed) has no second list.
  // Keep the same short cuts and boundary rules in that case.
  PlayWindow together(BasketPlaylist? other) {
    if (checkReasons.isNotEmpty ||
        (other != null &&
            (other.checkReasons.isEmpty ||
                path != other.path ||
                stamp != other.stamp ||
                sourceId != other.sourceId ||
                selected != other.selected ||
                clock != other.clock))) {
      throw const FormatException('两组回放的原片、范围或时钟不同');
    }
    final ordered = [...quickCuts, ...?other?.quickCuts]
      ..sort((a, b) => a.start.compareTo(b.start));
    final ranges = <SourceCut>[];
    for (final cut in ordered) {
      if (ranges.isNotEmpty && ranges.last.end == cut.start) {
        ranges.add(cut);
      } else {
        addSourceCut(ranges, cut);
      }
    }
    return PlayWindow(
      path: path,
      start: ranges.first.start,
      cuts: List.unmodifiable(ranges),
      stamp: stamp,
      sourceId: sourceId,
    );
  }

  static BasketPlaylist? fromReview(Json record, {bool checks = false}) {
    final key = checks ? 'checkPreview' : 'basketPreview';
    if (record[key] == null) return null;
    final r = _LiveReel(
      record.str('path'),
      record.integer('start'),
      record.integer('end'),
    );
    r.stamp = (record.integer('sourceSize'), record.integer('sourceModified'));
    r.sourceId = record['sourceId'] as String?;
    final batch = record.sub(key);
    if (checks) {
      final events = {for (final e in record.rows('events')) e.str('id'): e};
      final shown = {
        if (record['basketPreview'] != null)
          for (final cue in record.sub('basketPreview').rows('cues'))
            cue.str('id'),
      };
      for (final cue in batch.rows('cues')) {
        final e = events[cue['id']];
        if (e == null ||
            shown.contains(cue['id']) ||
            e['verdict'] != 'pending' ||
            e['scope'] == 'side' ||
            (batch['scope'] == 'target' && e['scope'] != 'target') ||
            !{'unknown', 'match'}.contains(e['phase']) ||
            e['pts'] != cue['pts'] ||
            e['ms'] != cue['ms'] ||
            e['hoop'] != cue['hoop'] ||
            cue.str('why').isEmpty) {
          throw const FormatException('查漏清单与当前候选不符');
        }
      }
    }
    r.receive(batch, checks: checks);
    if (r.baskets == null) throw const FormatException('缺少进球预览清单');
    return r.baskets;
  }

  PlayWindow player() => PlayWindow(
    path: path,
    start: cuts.first.start,
    cuts: cuts,
    stamp: stamp,
    sourceId: sourceId,
  );

  Widget button(BuildContext context) {
    if (checkReasons.isNotEmpty) {
      return Tooltip(
        message: '只看主清单外的待核线索，可能含其他篮筐。不会确认进球或改动球员。',
        child: OutlinedButton.icon(
          key: const ValueKey('play-check-reel'),
          icon: const Icon(Icons.play_circle_outline, size: 18),
          label: Text('连看查漏 ${cuts.length} 段'),
          onPressed: () =>
              showDialog<void>(context: context, builder: (_) => player()),
        ),
      );
    }
    final label = selected
        ? '已选主框'
        : includesPrefix
        ? '建议回看'
        : '建议主框';
    return Tooltip(
      message: includesPrefix
          ? '含篮筐失锁前在同一位置拍到的片段。仅预览原片，可能含热身，不确认得分。'
          : '未划分的时段可能含热身。仅预览原片，不确认得分。',
      child: FilledButton.tonalIcon(
        key: const ValueKey('play-basket-reel'),
        icon: const Icon(Icons.play_circle_fill_rounded, color: _green),
        label: Text('$label · 连看自动识别进球 ${cuts.length} 段'),
        onPressed: () =>
            showDialog<void>(context: context, builder: (_) => player()),
      ),
    );
  }
}

// Draft cues and the later verified list are independent. Neither is an edit.
class _LiveReel {
  _LiveReel(this.path, this.start, this.end);
  final String path;
  final int start, end;
  final cuts = <SourceCut>[];
  final pictures = <({int ms, Uint8List jpeg})>[];
  (int, int)? stamp;
  String? sourceId;
  (int, int, int)? clock;
  int lastCue = -1;
  BasketPlaylist? baskets;
  bool get available => cuts.isNotEmpty || baskets != null;

  void receive(Json batch, {bool checks = false}) {
    final scale = (batch['timeBase'] as List).cast<int>();
    final base = (batch.integer('origin'), scale.first, scale.last);
    final file = (batch.integer('size'), batch.integer('modified'));
    if (scale.length != 2 ||
        base.$2 <= 0 ||
        base.$3 <= 0 ||
        (clock != null && clock != base) ||
        (stamp != null && (stamp != file || sourceId != batch['sourceId']))) {
      throw const FormatException('原片变化，已停止初剪');
    }
    stamp = file;
    sourceId = batch['sourceId'] as String?;
    clock = base;
    int instant(Json row) {
      final pts = ((row.integer('pts') - base.$1) * base.$2 * 1000 / base.$3)
          .round();
      final ms = row.integer('ms');
      if ((pts - ms).abs() > 1) throw const FormatException('初剪时钟不符');
      return ms;
    }

    final cues = batch.rows('cues');
    if (baskets != null) throw const FormatException('进球预览清单已完成');
    if (batch['kind'] == (checks ? 'checks' : 'baskets')) {
      final scope = batch.str('scope');
      if (cues.isEmpty ||
          !{'target', 'suggested'}.contains(scope) ||
          file.$1 <= 0) {
        throw const FormatException('进球预览范围无效');
      }
      final seen = <String>{};
      final ranges = <SourceCut>[];
      final checked = <String, SourceCut>{};
      final quick = <SourceCut>[];
      var last = -1;
      for (final row in cues) {
        final at = instant(row);
        final a = math.max(start, row.integer('start'));
        final b = math.min(end, row.integer('end'));
        if (row.str('id').isEmpty ||
            !seen.add(row.str('id')) ||
            at < last ||
            at < a ||
            at >= b ||
            a < 0 ||
            b - a < 250) {
          throw const FormatException('进球预览区间无效');
        }
        last = at;
        // Touching ranges can sit on opposite sides of a cut or a phase change.
        final cut = (start: a, end: b);
        if (checks) checked[row.str('id')] = cut;
        quick.add(
          checks
              ? cut
              : (start: math.max(a, at - 1000), end: math.min(b, at + 1200)),
        );
        if (ranges.isNotEmpty && a == ranges.last.end) {
          ranges.add(cut);
        } else {
          addSourceCut(ranges, cut);
        }
      }
      baskets = BasketPlaylist._(
        path,
        List.unmodifiable(ranges),
        file,
        sourceId,
        scope == 'target',
        scope == 'suggested' && batch['includesPrefix'] == true,
        Map.unmodifiable({
          if (checks)
            for (final c in cues) c.str('id'): c.str('why'),
        }),
        Map.unmodifiable(checked),
        base,
        List.unmodifiable(quick),
      );
      return;
    }
    if (checks || batch['kind'] != null) {
      throw const FormatException('无法识别的预览清单');
    }
    for (final row in cues) {
      final ms = instant(row);
      final a = math.max(start, row.integer('start'));
      final b = math.min(end, row.integer('end'));
      if (ms < lastCue || ms < a || ms >= b) {
        throw const FormatException('初剪区间无效');
      }
      lastCue = ms;
      addSourceCut(cuts, (start: a, end: b));
    }
    if (pictures.isNotEmpty || cuts.isEmpty) return;
    for (final picture in batch.rows('pictures')) {
      final ms = instant(picture);
      if (ms < cuts.first.start ||
          ms >= cuts.first.end ||
          (pictures.isNotEmpty && ms <= pictures.last.ms)) {
        continue;
      }
      pictures.add((ms: ms, jpeg: base64Decode(picture.str('jpeg'))));
    }
  }
}

class _ReelPanel extends StatefulWidget {
  const _ReelPanel({
    required this.reel,
    required this.label,
    required this.stage,
    required this.progress,
    required this.onCancel,
  });
  final _LiveReel reel;
  final String label, stage;
  final double progress;
  final VoidCallback? onCancel;
  @override
  State<_ReelPanel> createState() => _ReelPanelState();
}

class _ReelPanelState extends State<_ReelPanel> {
  List<SourceCut>? playing;
  @override
  Widget build(BuildContext context) {
    final r = widget.reel;
    final pending = widget.stage == 'waitingToSave';
    final indeterminate = pending || widget.stage == 'grouping';
    return ColoredBox(
      color: const Color(0xee090e15),
      child: SafeArea(
        child: Center(
          child: SizedBox(
            width: 890,
            height: 610,
            child: Padding(
              padding: _pad,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Row(
                    children: [
                      const Icon(Icons.movie_outlined, color: _green),
                      _gap,
                      Text(
                        r.cuts.isEmpty ? '疑似进球预览' : '投篮初剪 · ${r.cuts.length} 段',
                        style: _heading,
                      ),
                      const Spacer(),
                      if (r.cuts.isNotEmpty)
                        const Text('全部篮筐候选 · 进球和出手者待核实', style: _small),
                    ],
                  ),
                  _gap,
                  Expanded(
                    child: playing != null
                        ? PlayWindow(
                            path: r.path,
                            start: playing!.first.start,
                            cuts: playing,
                            stamp: r.stamp,
                            sourceId: r.sourceId,
                            closeInline: () => setState(() => playing = null),
                          )
                        : r.pictures.isNotEmpty
                        ? _SilentLoop(reel: r)
                        : Center(
                            child: Text(
                              r.baskets != null
                                  ? '首段从 ${clipTime(r.baskets!.cuts.first.start)} 开始，可直接连看原片。'
                                  : '已找到投篮片段，可以播放原片。',
                            ),
                          ),
                  ),
                  _gap,
                  if (playing == null && r.baskets != null) ...[
                    Row(
                      children: [
                        r.baskets!.button(context),
                        _gap,
                        const Expanded(
                          child: Text('进球待确认，可能含热身。播放不影响分人。', style: _small),
                        ),
                      ],
                    ),
                  ],
                  if (playing == null && r.cuts.isNotEmpty)
                    Row(
                      children: [
                        TextButton.icon(
                          key: const ValueKey('play-first-look'),
                          icon: const Icon(Icons.play_arrow_rounded),
                          label: Text(r.baskets != null ? '仍看全部初剪' : '原片连播'),
                          onPressed: () => setState(
                            () => playing = List.unmodifiable(r.cuts),
                          ),
                        ),
                        _gap,
                        if (r.pictures.isNotEmpty)
                          const Expanded(
                            child: Text('上方为首段初剪，连播可听原声', style: _small),
                          ),
                      ],
                    ),
                  if (playing != null && r.baskets != null)
                    const Text('已筛出疑似进球，返回后可以连看。', style: _small),
                  const SizedBox(height: 15),
                  LinearProgressIndicator(
                    value: indeterminate ? null : widget.progress,
                    borderRadius: BorderRadius.circular(4),
                  ),
                  Row(
                    children: [
                      Expanded(child: Text(widget.label, style: _small)),
                      if (!indeterminate)
                        Text(
                          '${(100 * widget.progress).floor()}%',
                          style: _small,
                        ),
                      _gap,
                      if (widget.onCancel != null)
                        TextButton(
                          onPressed: widget.onCancel,
                          child: Text(pending ? '暂停等待' : '取消分析'),
                        ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _SilentLoop extends StatefulWidget {
  const _SilentLoop({required this.reel});
  final _LiveReel reel;
  @override
  State<_SilentLoop> createState() => _SilentLoopState();
}

class _SilentLoopState extends State<_SilentLoop> {
  int index = 0;
  Timer? next;

  @override
  void initState() {
    super.initState();
    schedule();
  }

  void schedule() {
    final frames = widget.reel.pictures;
    if (frames.length < 2) return;
    final following = (index + 1) % frames.length;
    final delay = following == 0
        ? 450
        : frames[following].ms - frames[index].ms;
    next = Timer(Duration(milliseconds: delay), () {
      if (!mounted) return;
      setState(() => index = following);
      schedule();
    });
  }

  @override
  void dispose() {
    next?.cancel();
    for (final picture in widget.reel.pictures) {
      unawaited(MemoryImage(picture.jpeg).evict());
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final picture = widget.reel.pictures[index];
    return Stack(
      fit: StackFit.expand,
      children: [
        const ColoredBox(color: Colors.black),
        Image.memory(
          picture.jpeg,
          fit: BoxFit.contain,
          gaplessPlayback: true,
          key: const ValueKey('first-look-frame'),
        ),
        Positioned(
          left: 12,
          bottom: 10,
          child: ColoredBox(
            color: Colors.black87,
            child: Padding(
              padding: const EdgeInsets.all(6),
              child: Text(clipTime(picture.ms)),
            ),
          ),
        ),
        Positioned(
          right: 10,
          bottom: 6,
          child: IconButton.filledTonal(
            tooltip: next == null ? '继续预览' : '暂停预览',
            icon: Icon(next == null ? Icons.play_arrow : Icons.pause),
            onPressed: () => setState(() {
              if (next == null) {
                schedule();
              } else {
                next!.cancel();
                next = null;
              }
            }),
          ),
        ),
      ],
    );
  }
}
