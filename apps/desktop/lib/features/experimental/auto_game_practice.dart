part of 'auto_game_studio.dart';

String _practiceTitle(String tag) => switch (tag) {
  'warmup' => '开赛前练习',
  'between_games' => '换队练习',
  _ => '',
};

bool _canMarkPractice(Json e) =>
    e['verdict'] != 'skip' &&
    e['scope'] != 'side' &&
    e['phase'] != 'unrelated' &&
    (e['result'] == 'likely' || e['verdict'] == 'keep');

extension _ChoosePractice on _State {
  List<Json> get practiceRows => events
      .where((e) => e.str('practice').isNotEmpty || _canMarkPractice(e))
      .toList();

  Future<void> choosePractice() async {
    if (busy || pickingPractice) return;
    final rows = practiceRows;
    if (rows.isEmpty) return;
    pickingPractice = true;
    try {
      Json? draft;
      final source = engine;
      if (source is PracticeDraftSource) {
        try {
          draft = await (source as PracticeDraftSource).readPracticeDraft();
        } on Exception catch (e) {
          if (mounted) say('无法读取练习草稿，可手动选择（${e.runtimeType}）');
        }
      }
      if (!mounted) return;
      final saved = await showDialog<int>(
        context: context,
        barrierDismissible: false,
        builder: (context) => _PracticePicker(
          engine: engine,
          draft: draft,
          rows: rows,
          game: game,
          save: (changes) =>
              applyEdit({'type': 'practice', 'changes': changes}),
        ),
      );
      if (saved != null && mounted) say('已更新 $saved 球。可用顶栏撤销整批标记。');
    } finally {
      pickingPractice = false;
    }
  }
}

/// Picks stay local until a single revision-checked journal entry is saved.
/// Each change addresses the event ID, never a rounded time or a list index.
class _PracticePicker extends StatefulWidget {
  const _PracticePicker({
    required this.engine,
    this.draft,
    required this.rows,
    required this.game,
    required this.save,
  });
  final List<Json> rows;
  final GameBridge engine;
  final Json? draft;
  final Json game;
  final Future<void> Function(Map<String, String>) save;

  @override
  State<_PracticePicker> createState() => _PracticePickerState();
}

// Navigation only. A fast second basket is never a practice verdict.
List<(int, int)> _nearbyGoals(List<Json> rows) {
  final runs = <(int, int)>[];
  for (var i = 1; i < rows.length; i++) {
    final a = rows[i - 1], b = rows[i];
    final gap = b.integer('ms') - a.integer('ms');
    if (!_canMarkPractice(a) ||
        !_canMarkPractice(b) ||
        a['epoch'] != b['epoch'] ||
        a['hoop'] != b['hoop'] ||
        gap < 600 ||
        gap > 6000) {
      continue;
    }
    if (runs.isNotEmpty && runs.last.$2 == i - 1) {
      runs.last = (runs.last.$1, i);
    } else {
      runs.add((i - 1, i));
    }
  }
  return runs;
}

// A manual insert, skip or change of basket can split a suggested group.
// Never extend a batch across a different event just because the endpoints survived.
List<(int, int)> _rotationGroups(List<Json> rows, List<Json> hints) {
  final starts = {for (var i = 0; i < rows.length; i++) rows[i].str('id'): i};
  final groups = <(int, int)>[];
  for (final hint in hints) {
    final ids = hint['ids'];
    if (ids is! List || ids.isEmpty) continue;
    final start = starts[ids.first];
    if (start == null || start + ids.length > rows.length) continue;
    final group = rows.sublist(start, start + ids.length);
    if (group.indexed.every((pair) {
      final (i, row) = pair;
      return _canMarkPractice(row) &&
          row['id'] == ids[i] &&
          row['hoop'] == group.first['hoop'] &&
          row['epoch'] == group.first['epoch'];
    })) {
      groups.add((start, start + ids.length - 1));
    }
  }
  return groups;
}

class _PracticePickerState extends State<_PracticePicker> {
  final scroll = ScrollController();
  final changes = <String, String>{};
  final history = <Map<String, String>>[];
  int index = 0;
  int? first;
  late final runs = _nearbyGoals(rows);
  late final rotations = _rotationGroups(
    rows,
    widget.game.rows('rotationHints'),
  );
  int? run;
  int? rotation;
  int nextRun = 0, nextRotation = 0;
  // A group has been displayed, not necessarily watched or adjudicated.
  // Never modify the saved verdict or make a replay unavailable.
  final presented = <int>{};
  int? unseen(List<(int, int)> groups) {
    for (var n = 0; n < groups.length; n++) {
      final (start, end) = groups[n];
      for (var i = start; i <= end; i++) {
        if (!presented.contains(i)) return n;
      }
    }
    return null;
  }

  int get last => rotation != null
      ? rotations[rotation!].$2
      : run == null
      ? index
      : runs[run!].$2;
  bool get grouped => last > index;
  Timer? seekDelay;
  bool saving = false, watching = false;
  String? error;
  List<Json> get rows => widget.rows;
  Json get current => rows[index];

  @override
  void dispose() {
    seekDelay?.cancel();
    scroll.dispose();
    super.dispose();
  }

  String tag(Json e) => changes[e.str('id')] ?? e.str('practice');

  // A replay draft is valid only for the original ordered list. Never
  // replace an existing decision, even when a timestamp still matches.
  late final suggested = matchDraft();
  Map<String, String> matchDraft() {
    final d = widget.draft;
    final result = <String, String>{};
    if (d == null ||
        d['sourceId'] is! String ||
        d['sourceId'] != widget.game['sourceId'] ||
        d['sourceSize'] is! int ||
        d['sourceSize'] != widget.game['sourceSize']) {
      return {};
    }
    final saved = d['events'];
    if (saved is! List || saved.length != rows.length) return {};
    for (var i = 0; i < rows.length; i++) {
      final e = rows[i], item = saved[i];
      if (item is! Json || item['id'] != e['id'] || item['ms'] != e['ms']) {
        return {};
      }
      final kind = item['origin'];
      if (kind == '') continue;
      if (!const {
        'rapid',
        'quiet',
        'between',
        'followup',
        'feedback',
      }.contains(kind)) {
        return {};
      }
      if (_canMarkPractice(e) &&
          e['phase'] == 'unknown' &&
          e.str('name').isEmpty &&
          !e.yes('corrected') &&
          e['verdict'] == 'pending' &&
          e.str('practice').isEmpty) {
        result[e.str('id')] = kind as String;
      }
    }
    return result;
  }

  bool calculating = false;

  Future<void> calculate() async {
    if (saving || changes.isNotEmpty) return;
    setState(() {
      saving = calculating = true;
      error = null;
    });
    try {
      final response = await widget.engine.call(
        'practice_preview',
        widget.game.identity,
      );
      if (!mounted) return;
      final hits = response.sub('suggestions');
      for (final e in rows) {
        final kind = hits[e.str('id')];
        if (kind is String &&
            _canMarkPractice(e) &&
            e['phase'] == 'unknown' &&
            e['verdict'] == 'pending' &&
            e.str('practice').isEmpty &&
            const {'rapid', 'quiet', 'between', 'followup'}.contains(kind)) {
          suggested[e.str('id')] = kind;
        }
      }
      if (suggested.isEmpty) error = '没有可靠的换队练习建议，已保留全部进球。';
    } on Exception catch (e) {
      if (mounted) error = '无法计算建议，未修改记录。$e';
      return;
    } finally {
      if (mounted) setState(() => saving = calculating = false);
    }
    if (mounted && suggested.isNotEmpty) await previewDraft();
  }

  Future<void> previewDraft() async {
    final auto = suggested.values.where((v) => v != 'feedback').length;
    final manual = suggested.length - auto;
    final apply = await showDialog<String>(
      context: context,
      builder: (c) => AlertDialog(
        title: const Text('预选换队练习球'),
        content: SingleChildScrollView(
          child: Text(
            [
              '请核对换队前的最后一球和补篮。预选可修改或撤回，保存前不会影响集锦。',
              for (final extra in [false, true])
                if (extra ? manual > 0 : auto > 0)
                  '${extra ? "批注补选 $manual 球" : "自动建议 $auto 球"}\n${[for (final (i, e) in rows.indexed)
                    if (suggested.containsKey(e.str("id")) && (suggested[e.str("id")] == "feedback") == extra) i + 1].join("、")}',
            ].join('\n\n'),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(c),
            child: const Text('取消'),
          ),
          if (manual > 0 && auto > 0)
            TextButton(
              key: const Key('practice-auto-only'),
              onPressed: () => Navigator.pop(c, 'auto'),
              child: Text('仅预选自动 $auto 球'),
            ),
          FilledButton(
            key: const Key('practice-all-draft'),
            onPressed: () => Navigator.pop(c, 'all'),
            child: Text('预选全部 ${suggested.length} 球'),
          ),
        ],
      ),
      barrierDismissible: false,
    );
    if (!mounted || apply == null || saving || changes.isNotEmpty) return;
    setState(() {
      history.add(Map.of(changes));
      for (final entry in suggested.entries) {
        if (apply == 'auto' && entry.value == 'feedback') continue;
        changes[entry.key] = 'between_games';
      }
      error = null;
    });
  }

  void mark(int a, int b, String value) {
    if (saving) return;
    final previous = Map.of(changes);
    setState(() {
      for (var i = a; i <= b; i++) {
        final e = rows[i], id = e.str('id');
        if (value.isNotEmpty && !_canMarkPractice(e)) continue;
        if (e.str('practice') == value) {
          changes.remove(id);
        } else {
          changes[id] = value;
        }
      }
      if (!mapEquals(previous, changes)) history.add(previous);
      first = null;
      error = null;
    });
  }

  void jump(int i, {bool play = false, int? group, int? change}) {
    if (saving || i < 0 || i >= rows.length) return;
    seekDelay?.cancel();
    seekDelay = null;
    if (watching) {
      // Navigation is local. Avoid opening a decoder for each intermediate click.
      seekDelay = Timer(const Duration(milliseconds: 120), () {
        if (mounted) setState(() => seekDelay = null);
      });
    }
    setState(() {
      index = i;
      run = group;
      rotation = change;
      if (group != null) nextRun = (group + 1) % runs.length;
      if (change != null) nextRotation = (change + 1) % rotations.length;
      if (change != null || group != null) {
        for (var j = index; j <= last; j++) {
          presented.add(j);
        }
      }
      if (play) watching = true;
    });
    if (scroll.hasClients) {
      final p = scroll.position;
      final y = i * 60.0;
      if (y < p.pixels || y + 60 > p.pixels + p.viewportDimension) {
        scroll.jumpTo(
          (y - p.viewportDimension / 2 + 30).clamp(0.0, p.maxScrollExtent),
        );
      }
    }
  }

  Future<void> close() async {
    if (saving) return;
    if (changes.isNotEmpty) {
      final discard = await showDialog<bool>(
        context: context,
        builder: (c) => AlertDialog(
          title: Text('放弃这 ${changes.length} 球的修改？'),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(c, false),
              child: const Text('继续挑选'),
            ),
            TextButton(
              onPressed: () => Navigator.pop(c, true),
              child: const Text('放弃修改'),
            ),
          ],
        ),
      );
      if (!mounted || discard != true) return;
    }
    if (mounted) Navigator.pop(context);
  }

  Future<void> submit() async {
    if (saving || changes.isEmpty || first != null) return;
    setState(() {
      saving = true;
      error = null;
    });
    try {
      await widget.save(Map.unmodifiable(changes));
      if (mounted) Navigator.pop(context, changes.length);
    } on LocalFailure catch (e) {
      if (mounted) setState(() => error = e.message);
    } on FormatException catch (e) {
      if (mounted) setState(() => error = e.message);
    } on Object catch (e) {
      if (mounted) setState(() => error = '未能核对保存结果（${e.runtimeType}），所选内容仍在。');
    } finally {
      if (mounted) setState(() => saving = false);
    }
  }

  Widget entry(int i) {
    final row = rows[i];
    final title = _practiceTitle(tag(row));
    final status = row['verdict'] == 'keep' ? '已保留' : '疑似进球';
    final phase = row['phase'] != 'unknown'
        ? ' · ${_phases[row['phase']]}'
        : '';
    return Material(
      color: index <= i && i <= last
          ? const Color(0xff303945)
          : Colors.transparent,
      child: InkWell(
        key: ValueKey('pick-${row.str('id')}'),
        onTap: () => jump(i),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 10),
          child: Row(
            children: [
              SizedBox(width: 34, child: Text('${i + 1}', style: _small)),
              Expanded(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Text(
                        clipTime(row.integer('ms')),
                        style: const TextStyle(
                          fontFeatures: [FontFeature.tabularFigures()],
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                    Text(
                      '${row.str('hoop').toUpperCase()} · $status$phase',
                      style: _small,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ],
                ),
              ),
              if (grouped && i > index + 1 && i < last)
                IconButton(
                  key: ValueKey('practice-tail-${row.str('id')}'),
                  tooltip: '从这球到组尾，第 ${i + 1}–${last + 1} 球标为换队练习',
                  onPressed:
                      rows.getRange(i, last + 1).any((e) => tag(e) == 'warmup')
                      ? null
                      : () => mark(i, last, 'between_games'),
                  icon: const Icon(Icons.playlist_add),
                ),
              if (first == i)
                _badge('起点', _blue)
              else if (grouped &&
                  i >= index &&
                  i <= last &&
                  tag(row) != 'warmup')
                Tooltip(
                  message: tag(row) == 'between_games'
                      ? '移除这球的换队标记'
                      : '把这球标为换队练习',
                  child: Checkbox(
                    key: ValueKey('practice-toggle-${row.str('id')}'),
                    value: tag(row) == 'between_games',
                    onChanged: (selected) =>
                        mark(i, i, selected == true ? 'between_games' : ''),
                    semanticLabel: '第 ${i + 1} 球换队练习',
                  ),
                )
              else if (title.isNotEmpty)
                _badge(title, _orange)
              else if (row.yes('rapid'))
                _badge('连续球', _blue),
              IconButton(
                tooltip: '看这一球的全景',
                onPressed: () => jump(i, play: true),
                icon: const Icon(Icons.play_circle_outline_rounded),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget screen() {
    final game = widget.game;
    final ms = current.integer('ms');
    if (!watching) {
      return Center(
        child: FilledButton.tonalIcon(
          onPressed: () =>
              jump(index, play: true, group: run, change: rotation),
          icon: const Icon(Icons.play_arrow_rounded),
          label: Text(
            !grouped ? '看出手前后的全景' : '连看第 ${index + 1}–${last + 1} 球的全景',
          ),
        ),
      );
    }
    if (seekDelay != null) {
      return const Center(child: Text('切换中…', style: _small));
    }
    final cuts = <SourceCut>[];
    if (grouped) {
      for (final row in rows.getRange(index, last + 1)) {
        final t = row.integer('ms');
        addSourceCut(cuts, (
          start: math.max(game.integer('start'), t - 3000),
          end: math.min(game.integer('end'), t + 1800),
        ));
      }
    }
    return PlayWindow(
      key: ValueKey((current.str('id'), last)),
      path: game.str('path'),
      cuts: cuts.isEmpty ? null : cuts,
      start: math.max(game.integer('start'), ms - 5000),
      end: math.min(game.integer('end'), rows[last].integer('ms') + 2300),
      stamp: (game.integer('sourceSize'), game.integer('sourceModified')),
      sourceId: game['sourceId'] as String?,
      closeInline: () => setState(() => watching = false),
    );
  }

  Widget actions() {
    final allowed = _canMarkPractice(current);
    final marked = tag(current).isNotEmpty;
    final begin = first;
    return Wrap(
      spacing: 8,
      runSpacing: 6,
      children: [
        if (grouped) ...[
          OutlinedButton(
            key: const Key('practice-after-first'),
            onPressed: () => mark(index + 1, last, 'between_games'),
            child: const Text('首球不动，其余标为换队练习'),
          ),
          FilledButton.tonal(
            key: const Key('practice-group'),
            onPressed: () => mark(index, last, 'between_games'),
            child: Text('第 ${index + 1}–${last + 1} 球均为换队练习'),
          ),
          TextButton(onPressed: () => jump(index), child: const Text('退出本组')),
          if (rows.getRange(index, last + 1).any((e) => tag(e).isNotEmpty))
            TextButton(
              onPressed: () => mark(index, last, ''),
              child: const Text('整组移除标记'),
            ),
        ] else if (begin == null) ...[
          OutlinedButton(
            key: const Key('warmup-through'),
            onPressed: allowed ? () => mark(0, index, 'warmup') : null,
            child: Text('开赛前练习  1–${index + 1}'),
          ),
          OutlinedButton(
            key: const Key('between-one'),
            onPressed: allowed
                ? () => mark(index, index, 'between_games')
                : null,
            child: const Text('这球是换队练习'),
          ),
          OutlinedButton(
            key: const Key('between-start'),
            onPressed: allowed ? () => setState(() => first = index) : null,
            child: const Text('从这球起选一段'),
          ),
          if (marked)
            TextButton(
              key: const Key('practice-clear'),
              onPressed: () => mark(index, index, ''),
              child: const Text('移除标记'),
            ),
        ] else ...[
          FilledButton.tonal(
            key: const Key('between-finish'),
            onPressed: allowed && index >= begin
                ? () => mark(begin, index, 'between_games')
                : null,
            child: Text(
              index >= begin
                  ? '换队练习  ${begin + 1}–${index + 1}'
                  : '请选择第 ${begin + 1} 球之后的终点',
            ),
          ),
          if (index >= begin)
            TextButton(
              onPressed: () => mark(begin, index, ''),
              child: const Text('整段移除标记'),
            ),
          TextButton(
            onPressed: () => setState(() => first = null),
            child: const Text('取消选段'),
          ),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final warm = rows.where((e) => tag(e) == 'warmup').length;
    final between = rows.where((e) => tag(e) == 'between_games').length;
    final freshRun = unseen(runs);
    final freshRotation = unseen(rotations);
    return PopScope(
      canPop: !saving && changes.isEmpty,
      onPopInvokedWithResult: (popped, _) {
        if (!popped && !saving) unawaited(close());
      },
      child: _PauseInput(
        absorbing: saving && !calculating,
        child: Dialog(
          insetPadding: const EdgeInsets.all(20),
          child: SizedBox(
            width: 1230,
            height: 775,
            child: Padding(
              padding: _pad,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Row(
                    children: [
                      const Text('挑练习球', style: _heading),
                      _gap,
                      Text('共 ${rows.length} 球', style: _small),
                      const Spacer(),
                      if (rotations.isNotEmpty) ...[
                        Tooltip(
                          message: freshRotation == null
                              ? '所有线索球号都已展示，可按原顺序重看。展示不会自动标记。'
                              : '人员衣着变化，可能包含制胜球。优先定位有新球号的组。',
                          child: OutlinedButton(
                            key: const Key('practice-next-rotation'),
                            onPressed: saving || first != null
                                ? null
                                : () {
                                    final n = freshRotation ?? nextRotation;
                                    jump(rotations[n].$1, change: n);
                                  },
                            child: Text(
                              freshRotation == null
                                  ? '重看线索 · ${rotations.length} 组'
                                  : rotation == null
                                  ? '换队线索 · ${rotations.length} 组'
                                  : '下组线索  ${rotation! + 1}/${rotations.length}',
                            ),
                          ),
                        ),
                        _gap,
                      ],
                      if (runs.isNotEmpty) ...[
                        Tooltip(
                          message: freshRun == null
                              ? '所有连进球号都已展示，可按原顺序重看。展示不会自动标记。'
                              : '同筐 6 秒内的进球。优先定位有新球号的组，快攻也可能连进。',
                          child: OutlinedButton.icon(
                            key: const Key('practice-next-group'),
                            onPressed: saving || first != null
                                ? null
                                : () {
                                    final n = freshRun ?? nextRun;
                                    jump(runs[n].$1, group: n);
                                  },
                            icon: const Icon(
                              Icons.fast_forward_rounded,
                              size: 18,
                            ),
                            label: Text(
                              freshRun == null
                                  ? '重看连进 · ${runs.length} 组'
                                  : run == null
                                  ? '定位连进 · ${runs.length} 组'
                                  : '下一组连进  ${run! + 1}/${runs.length}',
                            ),
                          ),
                        ),
                        _gap,
                      ],
                      _badge('开赛前 $warm', _orange),
                      _gap,
                      _badge('换队 $between', _blue),
                      IconButton(
                        tooltip: '返回',
                        onPressed: saving ? null : close,
                        icon: const Icon(Icons.close),
                      ),
                    ],
                  ),
                  const Text(
                    '按进球挑选，保存后从连看和个人集锦里移出。原判断、球员和阶段都保留。',
                    style: _small,
                  ),
                  _gap,
                  Expanded(
                    child: AbsorbPointer(
                      absorbing: saving,
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          SizedBox(
                            width: 325,
                            child: _card(
                              ListView.builder(
                                controller: scroll,
                                itemCount: rows.length,
                                itemExtent: 60,
                                itemBuilder: (_, i) => entry(i),
                              ),
                              padding: EdgeInsets.zero,
                            ),
                          ),
                          const SizedBox(width: 18),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                Expanded(
                                  child: ColoredBox(
                                    color: const Color(0xff0b0e14),
                                    child: screen(),
                                  ),
                                ),
                                Row(
                                  children: [
                                    Text(
                                      !grouped
                                          ? '第 ${index + 1} 球   ${clipTime(current.integer('ms'))}'
                                          : '${clipTime(current.integer('ms'))} – ${clipTime(rows[last].integer('ms'))}',
                                      style: const TextStyle(
                                        fontWeight: FontWeight.bold,
                                      ),
                                    ),
                                    _gap,
                                    if (!grouped && tag(current).isNotEmpty)
                                      _badge(
                                        _practiceTitle(tag(current)),
                                        _orange,
                                      ),
                                    const Spacer(),
                                    IconButton(
                                      tooltip: '上一球',
                                      onPressed: index > 0
                                          ? () => jump(index - 1)
                                          : null,
                                      icon: const Icon(
                                        Icons.skip_previous_rounded,
                                      ),
                                    ),
                                    IconButton(
                                      tooltip: '下一球',
                                      onPressed: index + 1 < rows.length
                                          ? () => jump(index + 1)
                                          : null,
                                      icon: const Icon(Icons.skip_next_rounded),
                                    ),
                                  ],
                                ),
                                actions(),
                                _gap,
                                Text(
                                  grouped
                                      ? '勾选单球，列表加号可从这球标到组尾。留意快攻、卡位和补篮。连看会跳过空档。'
                                      : rotation != null
                                      ? '人员衣着有变化，可能包含比赛球，请看全景后再选。'
                                      : '开赛前选最后一球。换队可以单选，也可依次选首球和末球。',
                                  style: _small,
                                ),
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                  _gap,
                  if (error != null)
                    Text(error!, style: const TextStyle(color: _orange)),
                  Row(
                    children: [
                      TextButton.icon(
                        key: const Key('practice-back'),
                        onPressed: saving || (first == null && history.isEmpty)
                            ? null
                            : () => setState(() {
                                if (saving) return;
                                if (first != null) {
                                  first = null;
                                  return;
                                }
                                if (history.isEmpty) return;
                                changes
                                  ..clear()
                                  ..addAll(history.removeLast());
                                error = null;
                              }),
                        icon: const Icon(Icons.undo, size: 18),
                        label: Text(first == null ? '撤回上次选择' : '取消起点'),
                      ),
                      if (suggested.isEmpty &&
                          rotations.isNotEmpty &&
                          changes.isEmpty &&
                          first == null &&
                          widget.draft == null)
                        OutlinedButton(
                          key: const Key('practice-calculate'),
                          onPressed: calculating
                              ? widget.engine.cancel
                              : saving
                              ? null
                              : calculate,
                          child: Text(calculating ? '停止分析' : '分析练习球'),
                        ),
                      if (suggested.isNotEmpty &&
                          changes.isEmpty &&
                          first == null)
                        OutlinedButton(
                          key: const Key('practice-preview'),
                          onPressed: saving ? null : previewDraft,
                          child: const Text('查看练习建议'),
                        ),
                      const Spacer(),
                      if (first != null)
                        const Text('选好终点后，请点「换队练习」', style: _small),
                      _gap,
                      TextButton(
                        onPressed: saving ? null : close,
                        child: const Text('取消'),
                      ),
                      _gap,
                      FilledButton(
                        key: const Key('practice-save'),
                        onPressed: saving || changes.isEmpty || first != null
                            ? null
                            : submit,
                        child: Text(
                          calculating
                              ? '核对原片中…'
                              : saving
                              ? '正在保存…'
                              : '保存 ${changes.length} 处修改',
                        ),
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
