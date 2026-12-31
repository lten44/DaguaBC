part of 'auto_game_studio.dart';

extension _Dialogs on _State {
  Future<void> play(
    String path,
    int start, {
    int? end,
    List<double>? centers,
  }) async {
    if (!mounted) return;
    final record = review ?? input;
    final original =
        record != null &&
        record.str('path') == path &&
        record['sourceSize'] != null;
    final ratio = centers == null
        ? null
        : game.integer('width') / game.integer('height');
    final normalized = centers?.map((v) => v / game.integer('width')).toList();
    await showDialog<void>(
      context: context,
      builder: (_) => PlayWindow(
        path: path,
        start: start,
        end: end,
        centers: normalized,
        ratio: ratio,
        stamp: original
            ? (record.integer('sourceSize'), record.integer('sourceModified'))
            : null,
        sourceId: original ? record['sourceId'] as String? : null,
      ),
    );
  }

  Future<bool> confirm(
    String title,
    Widget content,
    String done, {
    double width = 470,
  }) async {
    if (!mounted) return false;
    final result = await showDialog<bool>(
      context: context,
      builder: (c) => AlertDialog(
        title: Text(title),
        scrollable: true,
        content: SizedBox(width: width, child: content),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(c, false),
            child: const Text('返回'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(c, true),
            child: Text(done),
          ),
        ],
      ),
    );
    return result == true && mounted;
  }

  Future<void> groupDialog() async {
    final label = name.text.trim();
    if (label.isEmpty) {
      say('先输入整组使用的姓名。');
      return;
    }
    final g = current!.str('group'), items = groupTargets(g);
    if (items.isEmpty) return;
    final snapshot = game.identity;
    final checked = await showDialog<List<String>>(
      context: context,
      barrierDismissible: false,
      builder: (_) => _CompareKits(
        items: items,
        label: label,
        load: (ids) async => (await ask('compare', {
          ...snapshot,
          'group': g,
          'events': ids,
        })).rows('frames'),
        replay: (item) => play(
          game.str('path'),
          math.max(game.integer('start'), item.integer('ms') - 3500),
          end: math.min(game.integer('end'), item.integer('ms') + 1300),
        ),
      ),
    );
    if (mounted &&
        checked != null &&
        checked.isNotEmpty &&
        game['session'] == snapshot['session'] &&
        game['revision'] == snapshot['revision']) {
      await edit({
        'type': 'name_group',
        'group': g,
        'events': [for (final e in items) e['id']],
        'selected': checked,
        'name': label,
      }, note: '已更新 ${checked.length} 段，可撤销。');
    }
  }

  Future<void> manualDialog() async {
    var stamp = clipTime(showingMs ?? game.integer('start')), person = '';
    final ok = await confirm(
      '补一个已核实的进球',
      Column(
        children: [
          Text(
            '范围  ${clipTime(game.integer('start'))} – ${clipTime(game.integer('end'))}',
            style: _small,
          ),
          const SizedBox(height: 20),
          TextFormField(
            initialValue: stamp,
            onChanged: (s) => stamp = s,
            decoration: const InputDecoration(labelText: '进球时刻'),
          ),
          const SizedBox(height: 16),
          TextFormField(
            onChanged: (s) => person = s,
            maxLength: 32,
            decoration: const InputDecoration(labelText: '球员姓名，可稍后填写'),
          ),
          const Text('系统会定位到附近的原始帧，补球默认保留。', style: _small),
        ],
      ),
      '补球并保留',
    );
    if (!ok) return;
    try {
      await edit({
        'type': 'manual',
        'ms': readTime(stamp),
        'name': person,
        'hoop': 'manual',
      });
    } on FormatException catch (e) {
      say(e.message);
    }
  }

  Future<void> phaseDialog() async {
    if (busy || pickingPhases) return;
    var start = clipTime(game.integer('start')),
        endText = clipTime(game.integer('end'));
    var phase = current?.str('phase') ?? 'unknown';
    if (!_phases.containsKey(phase)) phase = 'unknown';
    final hints = game.rows('phaseSuggestions');
    Json? chosen;
    int? exactStart, exactEnd;
    var selectedRange = 0;
    String contextFor(Json h) => switch (h.str('reason')) {
      'multiball' => '多次出现两条同时运动的球路',
      'still_players' => '多人长时间停留，未见近框球路',
      'group_change' => '两段活跃画面之间人数明显减少',
      _ => '多人分散跑动，篮筐附近有球路',
    };
    final intervals = game.rows('intervals').reversed;
    final drafts = <({int low, int high, Json action})>[];
    bool saving = false, touched = false;
    String? error;

    ({int low, int high, Json action}) range() {
      final a = readTime(start), z = readTime(endText);
      if (a < game.integer('start') || z > game.integer('end') || a >= z) {
        throw const FormatException('请在分析范围内选择时间，结束要晚于开始。');
      }
      return (
        low: a,
        high: z,
        action: <String, Object?>{
          'type': 'phase',
          if (exactStart != null) 'start': exactStart else 'startMs': a,
          if (exactEnd != null) 'end': exactEnd else 'endMs': z,
          'phase': phase,
        },
      );
    }

    Future<void> accept(
      BuildContext modal,
      StateSetter refresh, {
      bool more = false,
    }) async {
      if (saving) return;
      try {
        if (more) {
          final entry = range();
          refresh(() {
            drafts.add(entry);
            start = entry.high < game.integer('end')
                ? clipTime(entry.high)
                : '';
            endText = '';
            selectedRange++;
            chosen = null;
            exactStart = entry.action['end'] as int?;
            exactEnd = null;
            touched = false;
            error = null;
          });
          return;
        }
        final all = [...drafts, if (drafts.isEmpty || touched) range()];
        final overlaps = all.indexed.any((entry) {
          final (index, section) = entry;
          bool crosses(int lo, int hi) => section.low < hi && section.high > lo;
          return intervals.any(
                (r) => crosses(r.integer('startMs'), r.integer('endMs')),
              ) ||
              all.take(index).any((r) => crosses(r.low, r.high));
        });
        refresh(() {
          saving = true;
          error = null;
        });
        if (overlaps &&
            !await confirm(
              '与已标记的区间重叠',
              const Text('只有重叠部分会改用较新的设置，保存后可以撤销。'),
              '更新重叠部分',
            )) {
          return;
        }
        if (!mounted || !modal.mounted) return;
        await applyEdit(
          all.length == 1
              ? all.single.action
              : {
                  'type': 'phases',
                  'intervals': [for (final item in all) item.action],
                },
        );
        if (modal.mounted) Navigator.pop(modal, all.length);
      } on FormatException catch (e) {
        error = e.message;
      } on LocalFailure catch (e) {
        error = e.message;
      } on Object catch (e) {
        error = '未能核对保存结果（${e.runtimeType}），时间仍保留在这里。';
      } finally {
        if (modal.mounted) refresh(() => saving = false);
      }
    }

    Future<void> close(BuildContext modal) async {
      if (saving) return;
      if ((touched || drafts.isNotEmpty) &&
          !await confirm('放弃本次划段？', const Text('尚未应用的时间不会保存。'), '放弃修改')) {
        return;
      }
      if (modal.mounted) Navigator.pop(modal);
    }

    pickingPhases = true;
    try {
      final saved = await showDialog<int>(
        context: context,
        barrierDismissible: false,
        builder: (_) => StatefulBuilder(
          builder: (modal, refresh) => PopScope<int>(
            canPop: false,
            onPopInvokedWithResult: (popped, _) {
              if (!popped && !saving) unawaited(close(modal));
            },
            child: AlertDialog(
              title: const Text('标记比赛阶段'),
              scrollable: true,
              content: SizedBox(
                width: 500,
                child: _PauseInput(
                  absorbing: saving,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        '比赛进球 ${game.integer('matchGoals')} 个。划阶段后，导出时可选「只剪已标记为比赛的片段」。用顶栏「挑练习球」标记的进球始终不导出。',
                        style: _small,
                      ),
                      if (hints.isNotEmpty) ...[
                        _gap,
                        const Text('点选建议填入时间，核对后再应用。', style: _small),
                        SizedBox(
                          height: hints.length == 1 ? 78 : 148,
                          child: ListView.builder(
                            primary: false,
                            itemCount: hints.length,
                            itemBuilder: (context, i) {
                              final h = hints[i];
                              final a = h.integer('startMs'),
                                  z = h.integer('endMs');
                              return ListTile(
                                key: ValueKey('phase-suggestion-$i'),
                                contentPadding: EdgeInsets.zero,
                                selected: chosen == h,
                                title: Text(
                                  '建议${_phases[h['phase']]}  ·  ${clipTime(a, precise: false)} – ${clipTime(z, precise: false)}',
                                ),
                                subtitle: Text(
                                  '${h.str('hoop').toUpperCase()}   ${contextFor(h)}',
                                  style: _small,
                                ),
                                trailing: IconButton(
                                  tooltip: '回看这段',
                                  onPressed: () =>
                                      play(game.str('path'), a, end: z),
                                  icon: const Icon(Icons.play_circle_outline),
                                ),
                                onTap: () => refresh(() {
                                  chosen = h;
                                  exactStart = h.integer('start');
                                  exactEnd = h.integer('end');
                                  touched = true;
                                  error = null;
                                  selectedRange++;
                                  start = clipTime(a);
                                  endText = clipTime(z);
                                  phase = h.str('phase');
                                }),
                              );
                            },
                          ),
                        ),
                      ],
                      if (current?.yes('rapid') ?? false)
                        const Text(
                          '这里有连续两球，可能在热身或换队。两球都会保留供你复核。',
                          style: _small,
                        ),
                      const SizedBox(height: 18),
                      Row(
                        key: ValueKey('bounds-$selectedRange'),
                        children: [
                          Expanded(
                            child: TextFormField(
                              initialValue: start,
                              key: const Key('phase-start'),
                              onChanged: (s) {
                                if (saving) return;
                                start = s;
                                exactStart = null;
                                if (!touched) refresh(() => touched = true);
                              },
                              decoration: const InputDecoration(
                                labelText: '开始',
                              ),
                            ),
                          ),
                          _gap,
                          Expanded(
                            child: TextFormField(
                              initialValue: endText,
                              key: const Key('phase-end'),
                              onChanged: (s) {
                                if (saving) return;
                                endText = s;
                                exactEnd = null;
                                if (!touched) refresh(() => touched = true);
                              },
                              decoration: const InputDecoration(
                                labelText: '结束',
                              ),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 14),
                      DropdownButtonFormField<String>(
                        key: ValueKey('phase-$selectedRange'),
                        initialValue: phase,
                        decoration: const InputDecoration(labelText: '阶段'),
                        items: [
                          for (final k in _phases.keys)
                            DropdownMenuItem(
                              value: k,
                              child: Text(_phases[k]!),
                            ),
                        ],
                        onChanged: (s) {
                          if (saving) return;
                          phase = s ?? phase;
                          if (!touched) refresh(() => touched = true);
                        },
                      ),
                      _gap,
                      const Text('从开始时刻生效，结束时刻除外。重叠部分使用最近一次设置。', style: _small),

                      if (drafts.isNotEmpty) ...[
                        _gap,
                        Row(
                          children: [
                            Text('暂存 ${drafts.length} 段，应用后一起保存'),
                            const Spacer(),
                            TextButton(
                              onPressed: () => refresh(() {
                                if (saving || drafts.isEmpty) return;
                                if (touched) {
                                  // Discard only the editor, not another staged range.
                                  final last = drafts.last;
                                  exactStart = last.action['end'] as int?;
                                  exactEnd = null;
                                  start = last.high < game.integer('end')
                                      ? clipTime(last.high)
                                      : '';
                                  endText = '';
                                  phase = last.action.str('phase');
                                  touched = false;
                                  selectedRange++;
                                } else {
                                  final removed = drafts.removeLast();
                                  exactStart = removed.action['start'] as int?;
                                  exactEnd = removed.action['end'] as int?;
                                  start = clipTime(removed.low);
                                  endText = clipTime(removed.high);
                                  phase = removed.action.str('phase');
                                  touched = true;
                                  selectedRange++;
                                }
                                chosen = null;
                                error = null;
                              }),
                              child: Text(touched ? '取消当前段' : '撤回上一段'),
                            ),
                          ],
                        ),
                        for (final entry in drafts.reversed)
                          Text(
                            '${clipTime(entry.low)} – ${clipTime(entry.high)}   ${_phases[entry.action['phase']]}',
                            style: _small,
                          ),
                      ],
                      if (intervals.isNotEmpty) ...[
                        _gap,
                        const Divider(),
                        _gap,
                        const Text('最近标记', style: _small),
                        for (final r in intervals.take(8))
                          Text(
                            '${clipTime(r.integer('startMs'))} – ${clipTime(r.integer('endMs'))}   ${_phases[r['phase']]}',
                          ),
                      ],
                    ],
                  ),
                ),
              ),
              actions: [
                if (error != null)
                  SizedBox(
                    width: 480,
                    child: Text(error!, style: const TextStyle(color: _orange)),
                  ),
                TextButton(
                  onPressed: saving ? null : () => close(modal),
                  child: const Text('返回'),
                ),
                OutlinedButton(
                  key: const Key('phase-add'),
                  onPressed: saving
                      ? null
                      : () => accept(modal, refresh, more: true),
                  child: const Text('暂存并划下一段'),
                ),
                FilledButton(
                  key: const Key('phase-apply'),
                  onPressed: saving ? null : () => accept(modal, refresh),
                  child: Text(saving ? '保存中…' : '应用阶段'),
                ),
              ],
            ),
          ),
        ),
      );
      if (mounted && saved != null && saved > 1) say('已应用 $saved 段，可在顶栏整批撤销。');
    } finally {
      pickingPhases = false;
    }
  }

  Future<void> exportDialog({bool direct = false}) async {
    var vertical = false, matches = false;
    final ready = game.integer('exportable');
    if (ready == 0) {
      await confirm(
        '还没有可导出的片段',
        const Text('请先选定主框，确认进球并填写球员姓名。手动补球只需姓名。无关画面不会导出。'),
        '知道了',
      );
      return;
    }
    final ok =
        direct ||
        await confirm(
          '生成个人集锦',
          StatefulBuilder(
            builder: (context, update) => Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  '已确认 ${game.integer('confirmed')} 个，具备导出条件 $ready 个。每位球员生成一个视频。',
                  style: _small,
                ),
                _gap,
                SegmentedButton<bool>(
                  expandedInsets: EdgeInsets.zero,
                  showSelectedIcon: false,
                  segments: const [
                    ButtonSegment(
                      value: false,
                      label: Text('原画幅'),
                      icon: Icon(Icons.crop_landscape_rounded),
                    ),
                    ButtonSegment(
                      value: true,
                      label: Text('竖屏 9:16'),
                      icon: Icon(Icons.crop_portrait_rounded),
                    ),
                  ],
                  selected: {vertical},
                  onSelectionChanged: (s) => update(() => vertical = s.single),
                ),
                _gap,
                if (vertical)
                  const Text('需有出手位置。可在候选画面点选人物，调整跟随中心。', style: _small),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('只剪已标记为比赛的片段'),
                  subtitle: Text(
                    matches
                        ? '将排除 ${events.where((e) => e.yes('exportable') && e['phase'] != 'match').length} 段非比赛或未分段视频'
                        : '可选 · 默认保留未分阶段、热身、暂停和换队片段',
                    style: _small,
                  ),
                  value: matches,
                  onChanged: (v) => update(() => matches = v),
                ),
              ],
            ),
          ),
          '查看片段清单',
        );
    if (!ok) return;
    final opts = {'vertical': vertical, 'matchesOnly': matches};
    List<Json>? groups;
    await run('核对片段时间', () async {
      groups = (await ask('plan', {...game.identity, ...opts})).rows('players');
    });
    if (groups == null || !mounted) return;
    if (groups!.isEmpty) {
      say('没有符合当前条件的片段。');
      return;
    }
    final go =
        direct ||
        await confirm(
          '导出前预览 · ${vertical ? '竖屏' : '原画幅'}',
          Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text('预览来自原片，使用导出区间和取景路径。将写入新文件夹，不覆盖已有文件。', style: _small),
              _gap,
              for (final group in groups!) ...[
                Text(
                  '${group.str('player')}  ·  ${group.rows('clips').length} 段',
                  style: _heading,
                ),
                for (final clip in group.rows('clips'))
                  ListTile(
                    contentPadding: EdgeInsets.zero,
                    leading: const Icon(
                      Icons.play_circle_outline,
                      color: _orange,
                    ),
                    title: Text(
                      '${clipTime(clip.integer('start'))} – ${clipTime(clip.integer('end'))}',
                    ),
                    subtitle: clip.rows('events').length > 1
                        ? Text(
                            '合并 ${clip.rows('events').length} 球  ·  ${clip.rows('events').map((e) => clipTime(e.integer('ms'))).join('、')}',
                            style: _small,
                          )
                        : null,
                    trailing: Text(
                      clip['phase'] == 'mixed'
                          ? '多个阶段'
                          : _phases[clip.str('phase')] ?? '',
                      style: _small,
                    ),
                    onTap: () => play(
                      game.str('path'),
                      clip.integer('start'),
                      end: clip.integer('end'),
                      centers: vertical ? clip.numbers('centers') : null,
                    ),
                  ),
                const Divider(),
                _gap,
              ],
            ],
          ),
          '选择文件夹并导出',
          width: 530,
        );
    if (!go) return;
    final path = await (widget.pickFolder ?? getDirectoryPath)();
    if (path == null || !mounted) return;
    Json? output;
    await run('准备生成视频', () async {
      output = await ask('export', {
        ...game.identity,
        ...opts,
        'destination': path,
      });
    });
    if (output == null || !mounted) return;
    final files = (output!['files'] as List).cast<String>(),
        players = output!.rows('players');
    final folder = output!.str('folder');
    await confirm(
      '已生成 ${files.length} 个个人集锦',
      Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SelectableText(folder, style: _small),
          _ExportLocation(folder),
          for (var i = 0; i < files.length; i++)
            ListTile(
              contentPadding: EdgeInsets.zero,
              leading: const Icon(
                Icons.play_circle_fill_rounded,
                color: _green,
              ),
              title: Text(players[i].str('player')),
              trailing: Text(clipTime(players[i].integer('duration'))),
              onTap: () => play(files[i], 0),
            ),
        ],
      ),
      '完成',
    );
  }
}

class _ExportLocation extends StatefulWidget {
  const _ExportLocation(this.folder);
  final String folder;

  @override
  State<_ExportLocation> createState() => _ExportLocationState();
}

class _ExportLocationState extends State<_ExportLocation> {
  String? message;
  bool busy = false;

  Future<void> perform({required bool copy}) async {
    if (busy) return;
    setState(() {
      busy = true;
      message = null;
    });
    String? result;
    try {
      if (copy) {
        await Clipboard.setData(ClipboardData(text: widget.folder));
        result = '位置已复制';
      } else {
        final dir = Directory(widget.folder);
        if (!dir.isAbsolute || !await dir.exists()) {
          result = '找不到导出文件夹，请检查上方路径。';
        } else {
          final windows = Platform.environment['SystemRoot'];
          if (windows == null) throw StateError('SystemRoot unavailable');
          await Process.start('$windows\\explorer.exe', [
            dir.absolute.path,
          ], mode: ProcessStartMode.detached);
        }
      }
    } catch (error) {
      debugPrint('Output location: $error');
      result = copy ? '复制失败，请选中上方路径手动复制。' : '无法打开文件夹，请复制位置。';
    }
    if (mounted) {
      setState(() {
        message = result;
        busy = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) => Wrap(
    crossAxisAlignment: WrapCrossAlignment.center,
    children: [
      if (Platform.isWindows)
        TextButton.icon(
          onPressed: busy ? null : () => perform(copy: false),
          icon: const Icon(Icons.folder_open_rounded, size: 18),
          label: const Text('打开文件夹'),
        ),
      TextButton.icon(
        onPressed: busy ? null : () => perform(copy: true),
        icon: const Icon(Icons.copy_rounded, size: 16),
        label: const Text('复制位置'),
      ),
      if (message case final text?)
        Semantics(liveRegion: true, child: Text(text, style: _small)),
    ],
  );
}
