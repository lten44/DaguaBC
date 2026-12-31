part of 'auto_game_studio.dart';

const _roleNames = {
  'target': '主框',
  'suggested': '建议主框',
  'choose': '待选',
  'side': '旁框',
  'possible_side': '可能旁框',
  'uncertain': '待核实',
  'manual': '手动',
};
const _results = {
  'likely': '自动识别',
  'outside': '偏出信号',
  'review': '待核实',
  'manual': '手动补球',
};
const _reasons = {
  'observed_descent': '球经过篮筐位置后继续下落',
  'front_of_rim': '球挡住了篮筐前沿，可能从筐前落下',
  'net_passage': '入框、出网和网形变化一致',
  'lateral_passage': '中央入框，网形变化后斜出',
  'raw_net_passage': '原帧可见穿网迹象，画幅未校准',
  'rim_net_pull': '篮圈遮挡球影，网兜上卷后回落',
  'net_weave': '网绳覆盖球面，球向下穿出，网形随之改变',
  'net_disagreement': '网前遮挡与穿网证据冲突，需复核',
  'net_fold': '前沿遮球，网兜上卷后球从网底落下',
  'rim_sequence': '球在两侧篮圈间回弹，随后穿网',
  'weak_observation': '连续观测不足',
  'occluded_rim': '篮筐遮挡时有球经过，请核实是否进球',
  'no_exit': '未看清出框',
  'weak_exit': '出框证据弱',
  'outside_path': '球路偏出',
  'bounce': '反弹',
  'gap_or_reversal': '球路间断或反向',
  'motion_only': '框下运动',
  'net_unlinked': '精查发现另一条过网轨迹，需单独核实',
  'no_crossing': '没有连续过筐轨迹',
  'central_motion': '框下中心有运动',
  'competing_ball': '可能重复或有多个球',
  'competing_hoop': '可能属于另一篮筐',
  'measured_primary': '实测穿过此框，另有重叠提名',
  'possible_projection': '可能是同一颗球的重复提名',
  'pixel_conflict': '过筐及侧向运动有冲突',
  'scale_conflict': '不同放大倍率结果有冲突',
  'unknown_geometry': '框或画幅待校准',
  'edge_or_side': '擦边或侧向经过',
  'unverified_interval': '篮筐锁定不稳定',
  'manual': '人工补球',
};
const _identityNotes = {
  'weak_contact': '接触证据弱',
  'hoop_check': '篮筐提名有重叠，暂不自动分组',
  'short_track': '人物轨迹过短',
  'unclear_kit': '衣着不清',
  'person_overlap': '人物重叠',
  'unchecked_group': '旧分组缺少出手复核，请逐球指定',
  'similar_kit': '多人衣着相似',
  'track_disagreement': '轨迹有分歧',
  'unpaired': '暂无可信的同人片段',
  'ambiguous_identity': '同人证据有分歧',
  'same_track': '同一人物轨迹',
  'multi_frame': '多帧衣着相近',
  'kit_print': '多帧球衣印字与穿着相符',
};

String _outcomeText(Json event, String fallback) {
  final first = event['firstRimMs'];
  final descent = event['ms'];
  if (first is int && descent is int && first >= 0 && first < descent) {
    return '${clipTime(first)} 触圈，${clipTime(descent)} 穿网';
  }
  return _reasons[event['reason']] ?? fallback;
}

// The first list follows the two playback queues. Keep unassigned hoops
// and explicit decisions available even when no clip can be generated.
bool _priorityShot(Json e, Map<String, String>? checks) =>
    e.str('practice').isEmpty &&
    e.str('scope') != 'side' &&
    e.str('verdict') != 'skip' &&
    (e['verdict'] == 'keep' ||
        e['result'] == 'manual' ||
        e['result'] == 'likely' ||
        (checks?.containsKey(e['id']) ?? false));

extension _Review on _State {
  List<List<Json>> get hoopGroups {
    final byBoard = <(int, String), List<Json>>{};
    for (final h in hoops) {
      final key = h.str('fixture');
      final id = (h.integer('epoch'), key.isEmpty ? h.str('id') : key);
      (byBoard[id] ??= []).add(h);
    }
    int priority(List<Json> items) {
      if (items.any((r) => r['role'] == 'target')) return 0;
      if (items.any((r) => r['role'] == 'suggested')) return 1;
      return 2;
    }

    return byBoard.values.toList()..sort((a, b) {
      final rank = priority(a).compareTo(priority(b));
      if (rank != 0) return rank;
      final t = a.first.integer('start').compareTo(b.first.integer('start'));
      return t != 0 ? t : a.first.str('id').compareTo(b.first.str('id'));
    });
  }

  String? bucket(Json e) {
    if (e.str('evidenceFor').isNotEmpty) return null;
    if (e['verdict'] == 'skip') return '已排除进球';
    if (e.str('practice').isNotEmpty ||
        e['scope'] == 'side' ||
        e['phase'] == 'unrelated') {
      return null;
    }
    if (e['verdict'] == 'pending' &&
        ((checks?.checkReasons.containsKey(e['id']) ?? false) ||
            (e['result'] == 'likely' &&
                !{'target', 'suggested'}.contains(e['scope'])))) {
      return '疑似进球';
    }
    if (e['result'] == 'likely') return '自动识别进球';
    return null;
  }

  void changeList(String? value) {
    if (busy || unsaved != null || value == null) return;
    refresh(() => filter = value);
    if (filtered.isEmpty) {
      refresh(clearFocus);
    } else if (!filtered.contains(current)) {
      unawaited(focusEvent(filtered.first));
    }
  }

  Widget categories() {
    final counts = <String, int>{'自动识别进球': 0, '疑似进球': 0, '已排除进球': 0};
    for (final e in events) {
      final type = bucket(e);
      if (type != null) counts[type] = counts[type]! + 1;
    }
    return Padding(
      padding: const EdgeInsets.fromLTRB(8, 8, 8, 0),
      child: Row(
        children: [
          for (final entry in counts.entries)
            Expanded(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 2),
                child: Material(
                  color: filter == entry.key
                      ? const Color(0xff37424b)
                      : const Color(0xff202631),
                  borderRadius: BorderRadius.circular(8),
                  child: InkWell(
                    key: ValueKey('category-${entry.key}'),
                    borderRadius: BorderRadius.circular(8),
                    onTap: () => changeList(entry.key),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        vertical: 5,
                        horizontal: 4,
                      ),
                      child: Column(
                        children: [
                          FittedBox(
                            child: Text(
                              entry.key,
                              style: TextStyle(
                                fontSize: 13,
                                color: filter == entry.key
                                    ? Colors.white
                                    : _sub,
                              ),
                            ),
                          ),
                          Text(
                            '${entry.value}',
                            style: TextStyle(
                              fontWeight: FontWeight.bold,
                              fontSize: 16,
                              color: entry.key == '自动识别进球'
                                  ? _green
                                  : entry.key == '疑似进球'
                                  ? _orange
                                  : _sub,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }

  List<Json> get filtered => events
      .where((e) => filter == '全部' || e.str('evidenceFor').isEmpty)
      .where(
        (e) => switch (filter) {
          '自动识别进球' || '疑似进球' || '已排除进球' => bucket(e) == filter,
          '疑似＋查漏' => _priorityShot(e, checks?.checkReasons),
          '重点' =>
            e.str('practice').isEmpty &&
                e.str('scope') != 'side' &&
                e.str('result') != 'outside' &&
                e.str('reason') != 'no_crossing' &&
                e.str('verdict') != 'skip',
          '查漏' => checks?.checkReasons.containsKey(e['id']) ?? false,
          '待确认' => e.str('practice').isEmpty && e.str('verdict') == 'pending',
          '练习球' => e.str('practice').isNotEmpty,
          '保留' => e.str('practice').isEmpty && e.str('verdict') == 'keep',
          '排除' => e.str('verdict') == 'skip',
          _ => true,
        },
      )
      .toList();

  List<String> get groups => events
      .map((e) => e.str('group'))
      .where((s) => s.isNotEmpty)
      .toSet()
      .toList();
  List<String> get names => (game['names'] as List).cast<String>();
  String groupTitle(String g) => '球员组 ${groups.indexOf(g) + 1}';
  String eventTitle(Json e) => e.str('evidenceFor').isNotEmpty
      ? '同球证据'
      : e.str('name').isNotEmpty
      ? e.str('name')
      : e.str('group').isNotEmpty
      ? groupTitle(e.str('group'))
      : e['release'] == null
      ? '未知球员'
      : '疑似出手者';
  bool disputed(String g) =>
      (game['disputedGroups'] as List? ?? const []).contains(g);
  List<Json> groupTargets(String g) => disputed(g)
      ? []
      : events
            .where(
              (e) =>
                  g.isNotEmpty &&
                  e.str('group') == g &&
                  !e.yes('corrected') &&
                  e.str('name').isEmpty &&
                  e['verdict'] != 'skip' &&
                  e.str('practice').isEmpty &&
                  e['scope'] != 'side',
            )
            .toList();

  Widget reviewList() => _card(
    Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                '${clipTime(game.integer('start'))} – ${clipTime(game.integer('end'))}',
                style: _heading,
              ),
              const SizedBox(height: 6),
              Text(
                '任一筐锁定 ${game.number('coverage')}%   ·   机位 ${game.integer('transitions') + 1}   ·   保留 ${game.integer('confirmed')}',
                style: _small,
              ),
              if (game['detector'] != null)
                Text(_devices(game.sub('detector')), style: _small),
              if (game['targetCoverage'] != null)
                Text(
                  '主框覆盖分析时长的 ${game.number('targetCoverage')}%  ·  仅已选段可导出',
                  style: _small,
                ),
              _gap,
              if (tab != '个人集锦' && baskets != null) baskets!.button(context),
              if (tab == '候选' && (checks != null || baskets != null)) ...[
                FittedBox(
                  fit: BoxFit.scaleDown,
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.center,
                    children: [
                      if (baskets != null)
                        Tooltip(
                          message: checks == null
                              ? '只看过筐前后，完整出手可用上方连看。不会写入判断。'
                              : '按时间连看两组的过筐画面。想看完整出手可单独连看自动识别进球。不会写入判断。',
                          child: FilledButton.tonalIcon(
                            key: const ValueKey('play-combined-reel'),
                            icon: const Icon(
                              Icons.fast_forward_rounded,
                              size: 18,
                            ),
                            label: Text(checks == null ? '快看过筐' : '一起快看'),
                            onPressed: () {
                              late final PlayWindow player;
                              try {
                                player = baskets!.together(checks);
                              } on FormatException catch (error) {
                                say(error.message);
                                return;
                              }
                              showDialog<void>(
                                context: context,
                                builder: (_) => player,
                              );
                            },
                          ),
                        ),
                      if (checks != null) checks!.button(context),
                      if (checks != null)
                        TextButton(
                          key: const ValueKey('show-checks'),
                          onPressed: () {
                            refresh(() {
                              tab = '候选';
                              filter = '查漏';
                            });
                            unawaited(focusEvent(filtered.first));
                          },
                          child: Text('逐条核对 ${checks!.checkReasons.length}'),
                        ),
                    ],
                  ),
                ),
              ],
              SegmentedButton<String>(
                style: SegmentedButton.styleFrom(
                  padding: const EdgeInsets.symmetric(horizontal: 3),
                ),
                showSelectedIcon: false,
                segments: [
                  ButtonSegment(
                    value: '候选',
                    label: Text('候选 ${filtered.length}'),
                  ),
                  ButtonSegment(
                    value: '篮筐',
                    label: Text('篮筐 ${hoopGroups.length}'),
                  ),
                  ButtonSegment(value: '球员', label: Text('球员')),
                  ButtonSegment(
                    value: '个人集锦',
                    label: FittedBox(child: Text('个人集锦')),
                  ),
                ],
                selected: {tab},
                onSelectionChanged: (s) => switchTab(s.single),
                expandedInsets: EdgeInsets.zero,
              ),
            ],
          ),
        ),
        const Divider(),
        Expanded(
          child: switch (tab) {
            '候选' => eventList(),
            '球员' => personList(),
            '个人集锦' => highlightList(),
            _ => hoopList(),
          },
        ),
      ],
    ),
    padding: EdgeInsets.zero,
  );

  Widget eventList() {
    final items = filtered;
    return Column(
      children: [
        categories(),
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 14),
          child: Row(
            children: [
              DropdownButton<String>(
                value: filter,
                underline: const SizedBox(),
                items: [
                  for (final s in [
                    '自动识别进球',
                    '疑似进球',
                    '已排除进球',
                    '疑似＋查漏',
                    '查漏',
                    '重点',
                    '全部',
                    '待确认',
                    '保留',
                    '练习球',
                    '排除',
                  ])
                    DropdownMenuItem(
                      value: s,
                      child: Text(s == '疑似＋查漏' ? '进球与查漏' : s),
                    ),
                ],
                onChanged: changeList,
              ),
              Expanded(
                child: Text(
                  '当前 ${items.length} 条 · 共 ${events.length} 条线索',
                  textAlign: TextAlign.end,
                  style: _small,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ],
          ),
        ),
        if (items.isEmpty)
          Expanded(
            child: Center(
              child: Padding(
                padding: _pad,
                child: Text(
                  events.isEmpty
                      ? '这段还没找到进球候选。\n检查篮筐、换个区间或手动补球。'
                      : filter == '查漏'
                      ? '没有待查线索。仍可在「全部」里回看。'
                      : '本筛选下暂无记录，可以查看全部。',
                  style: _small,
                ),
              ),
            ),
          )
        else
          Expanded(
            child: ListView.builder(
              key: PageStorageKey('events-$filter'),
              itemCount: items.length,
              itemBuilder: (_, i) => eventRow(items[i]),
            ),
          ),
        if (filter == '疑似＋查漏' &&
            items.isNotEmpty &&
            MediaQuery.sizeOf(context).height >= 800)
          const Padding(
            padding: EdgeInsets.all(10),
            child: Text('分组时确认进球，疑似球请回看。全部线索可在下拉菜单查看。', style: _small),
          ),
        if (filter == '重点')
          const Padding(
            padding: EdgeInsets.all(12),
            child: Text('全部中可查旁框、偏出、已排除和弱线索。', style: _small),
          ),
        if (filter == '查漏' && items.isNotEmpty)
          const Padding(
            padding: EdgeInsets.all(10),
            child: Text('仅供复核。请确认篮筐和球的最终落点。', style: _small),
          ),
      ],
    );
  }

  Widget eventRow(Json e) {
    final active = selected == e['id'];
    final check = filter == '疑似进球' || filter == '查漏' || filter == '疑似＋查漏'
        ? const {
            'other_hoop': '待选筐的疑似进球',
            'relock': '失锁前后，核对落点',
            'net': '球网或出网线索',
            'center': '筐心附近有运动',
            'crossing': '近筐球路待核',
          }[checks?.checkReasons[e['id']]]
        : null;
    final keep = e['verdict'] == 'keep', skip = e['verdict'] == 'skip';
    final stamp = e.str('practice').isNotEmpty
        ? _practiceTitle(e.str('practice'))
        : keep
        ? '保留'
        : skip
        ? '排除'
        : bucket(e) == '疑似进球'
        ? '疑似'
        : _results[e['result']] ?? '待确认';
    final color = keep
        ? _green
        : skip
        ? _sub
        : e['result'] == 'likely'
        ? _orange
        : _blue;
    return Material(
      color: active ? const Color(0xff30333c) : Colors.transparent,
      child: InkWell(
        key: ValueKey('event-${e.str('id')}'),
        onTap: () => focusEvent(e),
        child: Container(
          padding: const EdgeInsets.fromLTRB(12, 10, 14, 10),
          decoration: BoxDecoration(
            border: Border(
              left: BorderSide(
                width: 3,
                color: active ? _orange : Colors.transparent,
              ),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  Text(
                    clipTime(e.integer('ms')),
                    style: const TextStyle(
                      fontWeight: FontWeight.w700,
                      fontFeatures: [FontFeature.tabularFigures()],
                    ),
                  ),
                  _gap,
                  Expanded(
                    child: Text(
                      eventTitle(e),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  const SizedBox(width: 4),
                  _badge(stamp, color),
                ],
              ),
              const SizedBox(height: 5),
              Text(
                '${e.str('hoop').toUpperCase()} · ${_roleNames[e['scope']]}  /  ${_phases[e['phase']]}  ·  ${check ?? _outcomeText(e, '需复核')}',
                style: _small,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Future<void> namedPreview(String player) async {
    final cuts = <SourceCut>[];
    await run('核对个人集锦范围', () async {
      final plan = await ask('plan', game.identity);
      final chosen = plan
          .rows('players')
          .where((p) => p['player'] == player)
          .single;
      for (final clip in chosen.rows('clips')) {
        cuts.add((start: clip.integer('start'), end: clip.integer('end')));
      }
    });
    if (!mounted || cuts.isEmpty) return;
    await showReel(cuts);
  }

  Future<void> showReel(List<SourceCut> cuts) => showDialog<void>(
    context: context,
    builder: (_) => PlayWindow(
      path: game.str('path'),
      start: cuts.first.start,
      cuts: cuts,
      sourceId: game['sourceId'] as String?,
      stamp: game['sourceSize'] == null
          ? null
          : (game.integer('sourceSize'), game.integer('sourceModified')),
    ),
  );

  Widget? reelButton(String label, Iterable<Json> members) {
    final available =
        members
            .where(
              (e) =>
                  e['verdict'] != 'skip' &&
                  e['scope'] != 'side' &&
                  (e['verdict'] == 'keep' || e['result'] == 'likely'),
            )
            .toList()
          ..sort((a, b) => a.integer('ms').compareTo(b.integer('ms')));
    final cuts = <SourceCut>[];
    for (final item in available) {
      if (game['reelRanges'] == null) continue;
      final range = game.sub('reelRanges')[item.str('id')];
      if (range is List && range.length == 2) {
        addSourceCut(cuts, (start: range[0] as int, end: range[1] as int));
      }
    }
    if (cuts.isEmpty) return null;
    return IconButton(
      tooltip: '预览$label · ${cuts.length} 段',
      onPressed: () => showReel(cuts),
      icon: const Icon(Icons.play_circle_fill_rounded, color: _green),
    );
  }

  Widget highlightList() {
    final counts = <String, int>{};
    for (final e in events.where((e) => e.yes('exportable'))) {
      counts.update(e.str('name'), (v) => v + 1, ifAbsent: () => 1);
    }
    if (counts.isEmpty) {
      return Center(
        child: Padding(
          padding: _pad,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Text('还没有个人集锦', style: _heading),
              _gap,
              const Text('选好主框，在候选中填写球员姓名并确认进球。之后可按球员快捷键直接分组。', style: _small),
              _gap,
              TextButton(
                onPressed: () => switchTab('候选'),
                child: const Text('去分组'),
              ),
            ],
          ),
        ),
      );
    }
    return ListView(
      padding: const EdgeInsets.all(10),
      children: [
        Text('点球员连播已确认的进球 · 共 ${counts.length} 人', style: _small),
        _gap,
        FilledButton.icon(
          key: const Key('team-export'),
          onPressed: () => exportDialog(direct: true),
          icon: const Icon(Icons.drive_folder_upload_outlined),
          label: const Text('选择文件夹并导出全队'),
        ),
        const Text('原画幅，每人一条。竖屏请用顶栏「全队导出」。', style: _small),
        for (final entry
            in counts.entries.toList()..sort(
              (a, b) => playerKeys
                  .indexOf(a.key)
                  .compareTo(playerKeys.indexOf(b.key)),
            ))
          ListTile(
            key: ValueKey('highlight-${entry.key}'),
            contentPadding: const EdgeInsets.symmetric(horizontal: 6),
            leading: const Icon(
              Icons.play_circle_fill_rounded,
              color: _green,
              size: 32,
            ),
            title: Text(
              entry.key,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
            subtitle: Text('${entry.value} 个进球', style: _small),
            trailing: Text(playerKeyLabel(entry.key), style: _heading),
            onTap: () => namedPreview(entry.key),
          ),
      ],
    );
  }

  Widget personList() {
    final available = cardsFor('');
    final unassigned = events.where(
      (e) => e.str('name').isEmpty && e.str('group').isEmpty,
    );
    return ListView(
      children: [
        if (game.yes('legacyGroups'))
          const Padding(
            padding: _pad,
            child: Text('已隐藏旧版分组建议，人工姓名和保留记录仍在。可逐球指定，也可以重新分析。', style: _small),
          ),
        Padding(
          padding: _pad,
          child: Text(
            game.yes('playerModel')
                ? '${groups.length} 个自动建议组。点播放可连看疑似进球，核实后可整组命名。'
                : '本机人物模型不可用，请在片段中指定球员。',
            style: _small,
          ),
        ),
        if (available.isNotEmpty)
          Padding(
            padding: const EdgeInsets.fromLTRB(18, 0, 18, 12),
            child: FilledButton.tonalIcon(
              key: const ValueKey('compare-shots'),
              onPressed: () => compareShots(available),
              icon: const Icon(Icons.grid_view_rounded),
              label: Text('对照出手 · ${available.length} 球待命名'),
            ),
          ),
        for (final g in groups)
          ExpansionTile(
            leading: reelButton(groupTitle(g), groupTargets(g)),
            title: Text(groupTitle(g)),
            subtitle: Text(
              disputed(g) ? '组内有不同姓名，请逐球确认' : '${groupTargets(g).length} 段可命名',
              style: _small,
            ),
            children: [
              for (final e in events.where((e) => e['group'] == g)) eventRow(e),
            ],
          ),
        if (names.isNotEmpty)
          const Padding(
            padding: _pad,
            child: Text('已命名', style: _heading),
          ),
        for (final n in names)
          ExpansionTile(
            leading: events.any((e) => e['name'] == n && e.yes('exportable'))
                ? IconButton(
                    tooltip: '预览$n 的横版集锦',
                    onPressed: () => namedPreview(n),
                    icon: const Icon(
                      Icons.play_circle_fill_rounded,
                      color: _green,
                    ),
                  )
                : null,
            title: Text(n),
            subtitle: Text(
              '可导出 ${events.where((e) => e['name'] == n && e.yes('exportable')).length} 段',
              style: _small,
            ),
            children: [
              if (cardsFor(n).isNotEmpty)
                TextButton.icon(
                  icon: const Icon(Icons.play_circle_outline_rounded),
                  onPressed: () => playCards(cardsFor(n)),
                  label: Text('连看 ${cardsFor(n).length} 球 · 进球待确认'),
                ),
              for (final e in events.where((e) => e['name'] == n)) eventRow(e),
            ],
          ),
        ExpansionTile(
          title: Text('尚未分组  ${unassigned.length}'),
          initiallyExpanded: groups.isEmpty && names.isEmpty,
          children: [for (final e in unassigned) eventRow(e)],
        ),
      ],
    );
  }

  Future<void> toggleTarget(Json h, bool on) => setTargets([h], on);

  Future<void> setTargets(List<Json> items, bool on) {
    final h = items.first;
    final ids = hoops
        .where(
          (item) => item['epoch'] == h['epoch'] && item['role'] == 'target',
        )
        .map((item) => item.str('id'))
        .toSet();
    if (on) {
      ids.addAll(items.map((row) => row.str('id')));
    } else {
      ids.removeAll(items.map((row) => row.str('id')));
    }
    return edit({
      'type': 'targets',
      'epoch': h['epoch'],
      'hoops': ids.toList(),
    });
  }

  Widget hoopList() => ListView(
    children: [
      Padding(
        padding: _pad,
        child: Text(
          hoops.isEmpty
              ? '未能持续锁定篮筐，可返回预览点选补框。'
              : '勾选要剪辑的主框，可多选。同一机位其他框归为旁框，候选仍可查。机位断开后需重新核实。',
          style: _small,
        ),
      ),
      for (final group in hoopGroups)
        if (group.length == 1) hoopRow(group.first) else boardRow(group),
    ],
  );

  Widget boardRow(List<Json> items) {
    final h = items.first;
    final count = items.where((r) => r['role'] == 'target').length;
    final id = h.str('id');
    final sameArea = h.yes('area');
    final suggested = items.every((r) => r['role'] == 'suggested');
    final side = items.every((r) => r.yes('sideAdvice'));
    final advice = suggested
        ? '建议主框 · '
        : side
        ? '可能旁框 · '
        : '';
    return ExpansionTile(
      key: PageStorageKey('board-$id'),
      title: Text(
        '机位 ${h.integer('epoch') + 1} · ${id.toUpperCase()} 等 ${items.length} 段',
      ),
      subtitle: Text(
        count > 0
            ? '已选 $count 段，失锁间隙不计入'
            : sameArea
            ? '$advice三筐同屏位置吻合，可逐段核对'
            : '$advice疑似同一篮筐，可展开逐段查看',
        style: _small,
      ),
      leading: Tooltip(
        message: count == items.length ? '取消这几段主框' : '将这几段都设为主框',
        child: Checkbox(
          key: ValueKey('target-board-$id'),
          tristate: true,
          value: count == 0
              ? false
              : count == items.length
              ? true
              : null,
          onChanged: (_) => setTargets(items, count != items.length),
        ),
      ),
      children: [for (final item in items) hoopRow(item)],
    );
  }

  Widget hoopRow(Json h) => ListTile(
    selected: selectedHoop == h['id'],
    selectedTileColor: _line,
    leading: Checkbox(
      key: ValueKey("target-lock-${h.str('id')}"),
      value: h['role'] == 'target',
      onChanged: (v) => toggleTarget(h, v ?? false),
    ),
    title: Row(
      children: [
        Flexible(
          child: Text(
            '机位 ${h.integer('epoch') + 1} · ${h.str('id').toUpperCase()}',
            overflow: TextOverflow.ellipsis,
          ),
        ),
        _gap,
        _badge(
          h.yes('sideAdvice') ? '可能旁框' : _roleNames[h['role']] ?? '待核实',
          h['role'] == 'target'
              ? _green
              : h['role'] == 'suggested'
              ? _orange
              : _sub,
        ),
      ],
    ),
    subtitle: Text(
      '${clipTime(h.integer('start'), precise: false)} – ${clipTime(h.integer('last'), precise: false)}  ·  ${h.integer('samples')} 次观测'
      '${h.integer('supportCount') > 0 ? " · 篮板辅助" : ""}',
      style: _small,
    ),
    onTap: () => focusHoop(h),
  );

  Widget reviewBar() {
    final e = current, h = hoop;
    if (h != null) {
      return Row(
        children: [
          _badge(clipTime(h.integer('ms')), _blue),
          _gap,
          Expanded(
            child: Text(
              h['role'] == 'target' ? '主框已选好，回到候选核对进球。' : '核对实线标记的篮筐，再设为主框。',
              style: _small,
            ),
          ),
          if (h['role'] == 'target')
            TextButton(
              onPressed: () => switchTab('候选'),
              child: const Text('查看进球'),
            ),
          FilledButton(
            onPressed: () => toggleTarget(h, h['role'] != 'target'),
            child: Text(h['role'] == 'target' ? '取消主框' : '设为主框'),
          ),
        ],
      );
    }
    if (e == null) return const Text('没有选中候选。可查看篮筐或手动补球。', style: _small);
    if (e.str('evidenceFor').isNotEmpty) {
      final master = events
          .where((p) => p['id'] == e['evidenceFor'])
          .firstOrNull;
      return Row(
        children: [
          const Flexible(child: Text('本帧是同一进球的辅助证据，不单独计球。', style: _small)),
          _gap,
          if (master != null)
            OutlinedButton.icon(
              key: const Key('evidence-source'),
              onPressed: () => focusEvent(master),
              icon: const Icon(Icons.sports_basketball_outlined, size: 18),
              label: Text('去确认 ${clipTime(master.integer('ms'))}'),
            ),
        ],
      );
    }
    final ms = e.integer('ms'), g = e.str('group');
    final checking =
        tab == '候选' &&
        (filter == '查漏' ||
            (filter == '疑似＋查漏' || filter == '疑似进球') &&
                (checks?.checkReasons.containsKey(e['id']) ?? false));
    final cue = checking ? checks?.checkCuts[e['id']] : null;
    if (checking && cue == null) return const Text('没有待查线索。', style: _small);
    final aim = e['aim'] != null;
    final contact = e['reviewPts'] as int?;
    final ball = e['ballReplay'] == null ? null : e.sub('ballReplay');
    final reviewPts = shot?.integer('pts') ?? contact ?? ball?.integer('pts');
    final note = shot != null
        ? (_identityNotes[e['identity']] ?? '出手待核实')
        : contact != null
        ? '出手有争议，请核对球员'
        : ball != null
        ? '仅圈出篮球，出手人待确认'
        : '未能确定出手者';
    final releaseMs =
        shot?.integer('ms') ?? math.max(game.integer('start'), ms - 1100);
    final gate = e['scope'] != 'target' && e['scope'] != 'manual';
    final contextNote = e.str('practice').isNotEmpty
        ? '${_practiceTitle(e.str('practice'))} · 不随个人集锦导出'
        : e.yes('rapid') && e['phase'] == 'unknown'
        ? '连续两球，留意热身或换队'
        : _phases[e['phase']];
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: [
        Row(
          children: [
            _badge(clipTime(showingMs ?? ms), _blue),
            _gap,
            OutlinedButton.icon(
              onPressed: () => play(
                game.str('path'),
                cue?.start ?? math.max(ms - 3500, game.integer('start')),
                end: cue?.end ?? math.min(game.integer('end'), ms + 1400),
              ),
              icon: const Icon(Icons.play_arrow_rounded, size: 18),
              label: const Text('回放'),
            ),
            IconButton(
              key: const Key('annotateEvent'),
              tooltip: '逐帧画圈标注',
              onPressed: busy
                  ? null
                  : () => Navigator.of(context).push<void>(
                      MaterialPageRoute<void>(
                        builder: (_) => _FrameNotes(
                          bridge: engine,
                          event: {...game.identity, 'event': e['id']},
                          initialPts: showing == reviewPts ? reviewPts : null,
                        ),
                      ),
                    ),
              icon: const Icon(Icons.draw_outlined, size: 18),
            ),
            TextButton(
              onPressed: () =>
                  run('定位进球画面', () => showFrame(pts: e.integer('pts'))),
              child: const Text('过筐帧'),
            ),
            TextButton(
              onPressed: () => run(
                '定位出手画面',
                () => showFrame(pts: reviewPts, fallback: releaseMs),
              ),
              child: Text(
                shot != null
                    ? '出手帧'
                    : contact != null
                    ? '核对出手'
                    : ball != null
                    ? '跟球回看'
                    : '回看前一秒',
              ),
            ),
            if (!gate && e.str('practice').isEmpty)
              Expanded(
                child: ValueListenableBuilder<TextEditingValue>(
                  valueListenable: name,
                  builder: (_, value, _) {
                    final typed = value.text.trim();
                    final kept = e['verdict'] == 'keep';
                    final ready = e.yes('exportable') && typed == e.str('name');
                    return Text(
                      ready
                          ? '$typed 已加入集锦'
                          : e['phase'] == 'unrelated'
                          ? '无关画面不导出'
                          : e['verdict'] == 'skip'
                          ? '已排除 · 可重新确认'
                          : typed.isEmpty
                          ? '先回放核对，再填姓名或衣服颜色'
                          : kept
                          ? '点「更新保留」保存姓名'
                          : '点「确认进球」保存姓名和进球',
                      textAlign: TextAlign.end,
                      overflow: TextOverflow.ellipsis,
                      style: _small.copyWith(color: ready ? _green : _text),
                    );
                  },
                ),
              )
            else
              const Spacer(),
            if (gate)
              TextButton(
                onPressed: () => switchTab('篮筐'),
                child: const Text('确认主框'),
              ),
          ],
        ),
        const SizedBox(height: 4),
        Text(
          aiming
              ? '点击画面中的出手人，设置竖屏跟随中心。'
              : '${aim ? '竖屏中心已保存 · ' : ''}${_outcomeText(e, '待核实')}  ·  ${e.integer('pathCount')} 帧球路  ·  $note  ·  $contextNote',
          style: aiming ? _small.copyWith(color: _orange) : _small,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
        ),
        _gap,
        Row(
          children: [
            Expanded(
              child: TextField(
                controller: name,
                onTapOutside: (_) => FocusScope.of(context).unfocus(),
                maxLength: 32,
                decoration: InputDecoration(
                  labelText: '球员姓名',
                  counterText: '',
                  hintText: g.isEmpty ? '例如「紫衣」' : groupTitle(g),
                  suffixIcon: names.isEmpty
                      ? null
                      : PopupMenuButton<String>(
                          tooltip: '已命名的球员',
                          icon: const Icon(Icons.arrow_drop_down_rounded),
                          onSelected: (n) => name.text = n,
                          itemBuilder: (_) => [
                            for (final n in names)
                              PopupMenuItem(
                                value: n,
                                child: Row(
                                  children: [
                                    SizedBox(
                                      width: 30,
                                      child: Text(
                                        playerKeyLabel(n),
                                        style: _small,
                                      ),
                                    ),
                                    Flexible(
                                      child: Text(
                                        n,
                                        overflow: TextOverflow.ellipsis,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                          ],
                        ),
                ),
                onSubmitted: (_) => saveName(),
              ),
            ),
            Tooltip(
              message: '只保存这一球的姓名，不确认进球',
              child: TextButton(onPressed: saveName, child: const Text('仅此球')),
            ),
            if (groupTargets(g).isNotEmpty)
              OutlinedButton(
                onPressed: groupDialog,
                child: Text('命名整组 ${groupTargets(g).length}'),
              ),
            _gap,
            if (aim)
              IconButton(
                tooltip: '清除竖屏中心',
                onPressed: () =>
                    edit({'type': 'review', 'event': selected, 'aim': null}),
                icon: const Icon(Icons.clear_rounded),
              ),
            IconButton(
              tooltip: aiming ? '退出点选' : '点选竖屏出手位置',
              color: aiming || aim ? _orange : _sub,
              onPressed: () async {
                if (aiming) {
                  refresh(() => aiming = false);
                  return;
                }
                await run(
                  '定位出手画面',
                  () => showFrame(pts: reviewPts, fallback: releaseMs),
                );
                if (image != null) refresh(() => aiming = true);
              },
              icon: const Icon(Icons.center_focus_strong_outlined),
            ),
          ],
        ),
        if (tab == '候选' &&
            !gate &&
            e.str('practice').isEmpty &&
            e.str('phase') != 'unrelated' &&
            e.str('verdict') != 'skip')
          Padding(
            padding: const EdgeInsets.only(top: 5),
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Text(
                playerKeys.isEmpty
                    ? '输入一次姓名，之后按 1–9、Q–P 分组并确认进球'
                    : '按键确认并前进   ·   0 清除姓名     ${playerKeys.map((n) => "${playerKeyLabel(n)}  $n").join("     ")}',
                style: _small,
              ),
            ),
          ),
        _gap,
        Row(
          children: [
            FilledButton.icon(
              onPressed: canClassify ? () => classify('keep') : null,
              icon: const Icon(Icons.check_rounded, size: 18),
              label: Text(e['verdict'] == 'keep' ? '更新保留' : '确认进球'),
            ),
            _gap,
            OutlinedButton(
              onPressed: canClassify ? () => classify('skip') : null,
              child: const Text('排除'),
            ),
            TextButton(
              onPressed: canClassify ? () => classify('pending') : null,
              child: const Text('待确认'),
            ),
            const Spacer(),
            if (e['verdict'] == 'keep')
              Flexible(
                child: Text(
                  e.str('practice').isNotEmpty
                      ? _practiceTitle(e.str('practice'))
                      : e.yes('exportable')
                      ? '可导出'
                      : gate
                      ? '需确认主框'
                      : e.str('name').isEmpty
                      ? '需命名'
                      : '无关画面',
                  style: _small.copyWith(
                    color: e.yes('exportable') ? _green : _orange,
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            IconButton(
              tooltip: '上一球',
              onPressed: neighbor(-1),
              icon: const Icon(Icons.chevron_left_rounded),
            ),
            IconButton(
              tooltip: '下一球',
              onPressed: neighbor(1),
              icon: const Icon(Icons.chevron_right_rounded),
            ),
          ],
        ),
      ],
    );
  }

  VoidCallback? neighbor(int delta) {
    final pool = tab == '候选' ? filtered : events;
    final index = pool.indexOf(current ?? {});
    final target = index + delta;
    return index < 0 || target < 0 || target >= pool.length
        ? null
        : () => focusEvent(pool[target]);
  }

  Future<void> saveName() => edit({
    'type': 'review',
    'event': selected,
    'name': name.text.trim(),
  }, note: name.text.trim().isEmpty ? '姓名已清空。' : '已保存这一球的姓名。');
}
