part of 'auto_game_studio.dart';

Widget _card(Widget child, {EdgeInsets padding = _pad, Color color = _panel}) =>
    Container(
      padding: padding,
      decoration: BoxDecoration(
        color: color,
        borderRadius: _radius,
        border: Border.all(color: _line),
      ),
      child: Material(type: MaterialType.transparency, child: child),
    );

Widget _badge(String label, [Color color = _sub]) => Container(
  decoration: BoxDecoration(
    color: color.withValues(alpha: .12),
    borderRadius: BorderRadius.circular(6),
  ),
  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
  child: Text(
    label,
    style: TextStyle(color: color, fontSize: 12, fontWeight: FontWeight.w700),
  ),
);

Widget _timeField(TextEditingController c, String title) => TextField(
  controller: c,
  decoration: InputDecoration(labelText: title),
  keyboardType: TextInputType.datetime,
  style: const TextStyle(
    fontSize: 14,
    fontFeatures: [FontFeature.tabularFigures()],
  ),
);

class _ShotArc extends CustomPainter {
  const _ShotArc();

  @override
  void paint(Canvas canvas, Size size) {
    final line = Paint()
      ..color = _sub.withValues(alpha: .55)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2
      ..strokeCap = StrokeCap.round;
    // The last point of the flight is centred over the rim.
    final arc = Path()
      ..moveTo(12, 71)
      ..quadraticBezierTo(108, -46, 181, 57);
    final metric = arc.computeMetrics().first;
    for (double d = 0; d < metric.length; d += 10) {
      canvas.drawPath(metric.extractPath(d, d + 4), line);
    }
    canvas.drawLine(const Offset(213, 22), const Offset(213, 67), line);
    canvas.drawLine(const Offset(198, 60), const Offset(213, 60), line);
    for (var i = 0; i <= 4; i++) {
      canvas.drawLine(
        Offset(164 + i * 8.5, 61),
        Offset(170 + i * 5.5, 86),
        line,
      );
    }
    canvas.drawLine(const Offset(170, 86), const Offset(192, 86), line);
    canvas.drawLine(const Offset(167, 73), const Offset(195, 73), line);
    canvas.drawLine(
      const Offset(162, 60),
      const Offset(200, 60),
      line
        ..color = _orange
        ..strokeWidth = 4,
    );
  }

  @override
  bool shouldRepaint(_ShotArc oldDelegate) => false;
}

extension _Controls on _State {
  void togglePreview(int index) {
    refresh(() {
      if (!pickedHoops.remove(index)) pickedHoops.add(index);
    });
  }

  void pointAtHoop(Offset point) {
    final w = input!.integer('width'), h = input!.integer('height');
    final matches = input!.rows('choices').where((item) {
      if (!item.yes('selectable')) return false;
      final b = item.numbers('box');
      return Rect.fromLTRB(
        b[0],
        b[1],
        b[2],
        b[3],
      ).inflate(.009 * w).contains(Offset(point.dx * w, point.dy * h));
    }).toList();
    if (matches.length == 1) {
      togglePreview(matches.single.integer('index'));
    } else {
      say('请点画面里的完整篮筐，或在右侧选编号。');
    }
  }

  Widget header() => Padding(
    padding: const EdgeInsets.fromLTRB(20, 13, 20, 13),
    child: Row(
      children: [
        if (!home)
          IconButton(
            onPressed: history,
            tooltip: '回到录像列表',
            icon: const Icon(Icons.arrow_back_rounded),
          ),
        Image.asset('assets/brand/dagua-icon.png', height: 32, width: 32),
        _gap,
        const Text('DaguaBC', style: _heading),
        _gap,
        if (review == null || MediaQuery.sizeOf(context).width >= 1140)
          _badge('1.0 本机版', _orange),
        const SizedBox(width: 24),
        Expanded(
          child: Text(
            (input ?? review)?.str('file') ?? '',
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(fontWeight: FontWeight.w600),
          ),
        ),
        if (home) ...[
          const Icon(Icons.lock_outline_rounded, color: _green, size: 17),
          _gap,
          const Text('仅在此电脑处理', style: _small),
        ],
        if (review != null) ...[
          IconButton(
            tooltip: '撤销',
            onPressed: game.yes('canUndo')
                ? () => edit({'type': 'undo'})
                : null,
            icon: const Icon(Icons.undo_rounded),
          ),
          IconButton(
            tooltip: '恢复',
            onPressed: game.yes('canRedo')
                ? () => edit({'type': 'redo'})
                : null,
            icon: const Icon(Icons.redo_rounded),
          ),
          _gap,
          if (practiceRows.isNotEmpty) ...[
            Tooltip(
              message: '可选。只排除你保存的练习球，随时可以恢复。',
              child: TextButton.icon(
                key: const Key('choose-practice'),
                onPressed: choosePractice,
                style: TextButton.styleFrom(foregroundColor: _sub),
                icon: const Icon(Icons.filter_alt_outlined, size: 18),
                label: Builder(
                  builder: (context) {
                    final count = events
                        .where((e) => e.str('practice').isNotEmpty)
                        .length;
                    return Text(
                      count == 0 ? '挑练习球 · 可选' : '已排除练习球 $count',
                      style: count == 0
                          ? null
                          : const TextStyle(color: _orange),
                    );
                  },
                ),
              ),
            ),
            _gap,
          ],
          TextButton.icon(
            onPressed: phaseDialog,
            style: TextButton.styleFrom(foregroundColor: _sub),
            icon: const Icon(Icons.timer_outlined, size: 18),
            label: const Text('比赛阶段'),
          ),
          _gap,
          OutlinedButton.icon(
            onPressed: manualDialog,
            icon: const Icon(Icons.add, size: 18),
            label: const Text('补球'),
          ),
          _gap,
          if (game.integer('exportable') == 0)
            OutlinedButton.icon(
              key: const Key('first-highlight'),
              onPressed: () {
                if (tab == '篮筐' && hoop != null && hoop!['role'] != 'target') {
                  say('核对画面后，点下方「设为主框」。');
                } else if (current != null &&
                    current!['scope'] == 'suggested' &&
                    hoops.isNotEmpty) {
                  switchTab('篮筐');
                } else if (tab != '候选' || current == null) {
                  switchTab('候选');
                  if (filtered.isEmpty) say('当前筛选没有候选。切换到「全部」或手动补球。');
                } else {
                  exportDialog();
                }
              },
              icon: const Icon(Icons.arrow_forward_rounded, size: 18),
              label: Text(
                tab == '篮筐' && hoop != null && hoop!['role'] != 'target'
                    ? '核对篮筐'
                    : current?['scope'] == 'suggested' && hoops.isNotEmpty
                    ? '去选主框'
                    : tab != '候选' || current == null
                    ? '查看候选'
                    : '如何导出',
              ),
            )
          else
            FilledButton.icon(
              onPressed: exportDialog,
              icon: const Icon(Icons.video_library_outlined, size: 18),
              label: Text('全队导出  ${game.integer('exportable')}'),
            ),
        ],
      ],
    ),
  );

  Widget welcome() => Center(
    child: ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 1360),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Expanded(
            flex: 3,
            child: DropTarget(
              onDragEntered: (_) => refresh(() => dragging = true),
              onDragExited: (_) => refresh(() => dragging = false),
              onDragDone: (d) {
                refresh(() => dragging = false);
                if (d.files.length == 1) {
                  unawaited(inspect(d.files.first.path));
                } else {
                  say('请一次选择一段原始录像。');
                }
              },
              child: _card(
                Center(
                  child: SingleChildScrollView(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const ExcludeSemantics(
                          child: CustomPaint(
                            painter: _ShotArc(),
                            child: SizedBox(
                              width: 226,
                              height: 98,
                              child: Stack(
                                children: [
                                  Positioned(
                                    left: 90,
                                    top: 0,
                                    child: ColoredBox(
                                      color: _panel,
                                      child: Icon(
                                        Icons.sports_basketball_rounded,
                                        size: 34,
                                        color: _orange,
                                      ),
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(height: 24),
                        Text(
                          dragging ? '松开导入录像' : '从比赛录像到个人集锦',
                          style: TextStyle(
                            fontSize: 30,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        const SizedBox(height: 12),
                        Text(
                          '自动找进球，复核疑似球，按快捷键分组',
                          style: TextStyle(color: _sub, fontSize: 16),
                        ),
                        const SizedBox(height: 30),
                        FilledButton.icon(
                          onPressed: choose,
                          icon: const Icon(Icons.video_file_outlined),
                          style: FilledButton.styleFrom(
                            minimumSize: const Size(176, 48),
                          ),
                          label: const Text('选择本机录像'),
                        ),
                        const SizedBox(height: 16),
                        const Text('也可拖入 MP4、MOV 或 M4V 文件', style: _small),
                        const SizedBox(height: 32),
                        const Text(
                          '选篮筐   →   核对进球和球员   →   导出集锦',
                          style: _small,
                        ),
                      ],
                    ),
                  ),
                ),
                color: dragging ? const Color(0xff293040) : _panel,
              ),
            ),
          ),
          const SizedBox(width: 16),
          Expanded(
            flex: 2,
            child: _card(
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      const Icon(Icons.history_rounded, color: _blue),
                      _gap,
                      const Text('继续剪辑', style: _heading),
                      const Spacer(),
                      if (Platform.isWindows)
                        TextButton.icon(
                          key: const Key('inherited-projects'),
                          onPressed: () =>
                              run('打开历史工程', InheritedWorkspace.launch),
                          style: TextButton.styleFrom(foregroundColor: _sub),
                          icon: const Icon(
                            Icons.folder_open_outlined,
                            size: 17,
                          ),
                          label: const Text('历史工程'),
                        ),
                      IconButton(
                        tooltip: '刷新列表',
                        onPressed: history,
                        icon: const Icon(Icons.refresh_rounded),
                      ),
                    ],
                  ),
                  const Divider(),
                  Expanded(
                    child: CustomScrollView(
                      slivers: [
                        SliverList.list(
                          children: [
                            if (inheritedProjects != null)
                              FutureBuilder<List<InheritedProject>>(
                                future: inheritedProjects,
                                builder: (context, snapshot) {
                                  if (snapshot.hasError) {
                                    return Tooltip(
                                      message: snapshot.error.toString(),
                                      child: const Text(
                                        '历史工程列表读取失败，请刷新或打开历史工程查看。',
                                        style: _small,
                                      ),
                                    );
                                  }
                                  final projects = snapshot.data;
                                  if (projects == null) {
                                    return const Text(
                                      '正在读取历史工程…',
                                      style: _small,
                                    );
                                  }
                                  if (projects.isEmpty) {
                                    return const SizedBox.shrink();
                                  }
                                  return Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                      Text(
                                        '已继承的工程 · ${projects.length}   点击继续审核',
                                        style: _small,
                                      ),
                                      const SizedBox(height: 6),
                                      for (final project in projects)
                                        ListTile(
                                          key: ValueKey(
                                            'inherited-${project.path}',
                                          ),
                                          enabled: project.available,
                                          dense: true,
                                          contentPadding:
                                              const EdgeInsets.symmetric(
                                                horizontal: 4,
                                              ),
                                          leading: const Icon(
                                            Icons.folder_outlined,
                                            color: _blue,
                                            size: 20,
                                          ),
                                          title: Text(
                                            project.name,
                                            maxLines: 1,
                                            overflow: TextOverflow.ellipsis,
                                          ),
                                          trailing: Text(
                                            project.available
                                                ? clipTime(
                                                    project.duration,
                                                    precise: false,
                                                  )
                                                : '暂不可用',
                                            style: _small,
                                          ),
                                          onTap: project.available
                                              ? () => run(
                                                  '正在打开${project.name}',
                                                  () =>
                                                      InheritedWorkspace.launch(
                                                        project.path,
                                                      ),
                                                )
                                              : null,
                                        ),
                                      const Divider(),
                                    ],
                                  );
                                },
                              ),
                            const Text('最近分析的录像', style: _small),
                            _gap,
                            if (recent.isEmpty)
                              const Center(
                                child: Text('分析完成后，可以从这里接着剪', style: _small),
                              ),
                          ],
                        ),
                        SliverList.separated(
                          itemCount: recent.length,
                          separatorBuilder: (_, i) => const Divider(),
                          itemBuilder: (context, i) {
                            final item = recent[i];
                            final date =
                                DateTime.tryParse(
                                  item.str('created'),
                                )?.toLocal().toString().split('.').first ??
                                '';
                            return ListTile(
                              leading: const Icon(
                                Icons.movie_outlined,
                                color: _sub,
                              ),
                              contentPadding: const EdgeInsets.symmetric(
                                vertical: 6,
                                horizontal: 4,
                              ),
                              title: Text(
                                item.str('file'),
                                overflow: TextOverflow.ellipsis,
                              ),
                              subtitle: Text(
                                '${clipTime(item.integer('start'))} – ${clipTime(item.integer('end'))}\n$date',
                                style: _small,
                              ),
                              isThreeLine: true,
                              trailing: const Icon(Icons.chevron_right_rounded),
                              onTap: () => openSession(item),
                            );
                          },
                        ),
                      ],
                    ),
                  ),
                  const Divider(),
                  if (engine is LocalGameBridge)
                    TextButton.icon(
                      onPressed: busy ? null : () => run('检查本地模型', () async {
                        await ensureModels(manage: true);
                      }),
                      icon: const Icon(Icons.folder_open_outlined, size: 17),
                      label: const Text('管理识别模型'),
                    ),
                  _gap,
                  DropdownButtonFormField<String>(
                    initialValue: device,
                    decoration: const InputDecoration(labelText: '识别设备'),
                    items: const [
                      DropdownMenuItem(
                        value: 'dml',
                        child: Text('优先使用显卡 · DirectML'),
                      ),
                      DropdownMenuItem(value: 'cpu', child: Text('使用 CPU')),
                    ],
                    onChanged: (d) => refresh(() => device = d ?? device),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    ),
  );

  Widget savePending() => Positioned.fill(
    child: ColoredBox(
      color: Colors.black87,
      child: Center(
        child: SizedBox(
          width: 420,
          child: _card(
            Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('分析完成，尚未保存', style: _heading),
                _gap,
                Text(
                  unsaved!.str('file'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
                _gap,
                Text(
                  problem.isEmpty
                      ? '本机记录库正在使用中。结果暂存在内存里，重试保存无需重新分析。关闭程序会丢失本次结果。'
                      : problem,
                  style: _small,
                ),
                _gap,
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    TextButton(
                      onPressed: () => resolveDraft(discard: true),
                      child: const Text('放弃本次结果'),
                    ),
                    _gap,
                    FilledButton(
                      onPressed: resolveDraft,
                      child: const Text('重试保存'),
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

  void cancelAnalysis() {
    refresh(() {
      cancelling = true;
      reel = null;
    });
    engine.cancel();
  }

  Widget loading() => Positioned.fill(
    child: reel != null && reel!.available && !cancelling
        ? _ReelPanel(
            reel: reel!,
            label: _progressLabels[stage] ?? label,
            stage: stage,
            progress: progress,
            onCancel: cancellable ? cancelAnalysis : null,
          )
        : ColoredBox(
            color: Colors.black54,
            child: Center(
              child: SizedBox(
                width: 366,
                child: _card(
                  Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: Text(
                              _progressLabels[stage] ?? label,
                              style: _heading,
                            ),
                          ),
                          if (stage.isNotEmpty &&
                              stage != 'waitingToSave' &&
                              stage != 'grouping')
                            Text(
                              '${(progress * 100).floor()}%',
                              style: const TextStyle(color: _orange),
                            ),
                        ],
                      ),
                      const SizedBox(height: 18),
                      LinearProgressIndicator(
                        value:
                            stage.isEmpty ||
                                stage == 'waitingToSave' ||
                                stage == 'grouping'
                            ? null
                            : progress,
                        borderRadius: BorderRadius.circular(6),
                      ),
                      _gap,
                      Text(
                        stage == 'waitingToSave'
                            ? '记录库暂时被占用，可以暂停等待，稍后重试保存。'
                            : '只读取本机原片，分析完成后保存记录。',
                        style: _small,
                      ),
                      if (cancellable)
                        Align(
                          alignment: Alignment.centerRight,
                          child: TextButton(
                            onPressed: cancelling ? null : cancelAnalysis,
                            child: Text(
                              cancelling
                                  ? '正在停止…'
                                  : stage == 'waitingToSave'
                                  ? '暂停等待'
                                  : '取消分析',
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              ),
            ),
          ),
  );

  Widget workspace() => Row(
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [
      Expanded(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Expanded(
              child: ClipRRect(borderRadius: _radius, child: surface()),
            ),
            _gap,
            if (input != null)
              importBar()
            else
              _card(reviewBar(), padding: const EdgeInsets.all(14)),
          ],
        ),
      ),
      const SizedBox(width: 16),
      SizedBox(
        width: MediaQuery.sizeOf(context).width < 1140 ? 350 : 393,
        child: input != null ? setup() : reviewList(),
      ),
    ],
  );

  Widget surface() {
    final data = input ?? game;
    final w = data.integer('width'), h = data.integer('height');
    if (image == null) {
      if (input == null && current == null && hoop == null) {
        final choices = filtered;
        if (tab == '候选' && choices.isNotEmpty) {
          final next =
              choices
                  .where((e) => e.integer('ms') >= (continueAt ?? 0))
                  .firstOrNull ??
              choices.last;
          return Center(
            child: FilledButton.tonalIcon(
              key: const Key('resume-after-mark'),
              onPressed: () => focusEvent(next),
              icon: const Icon(Icons.play_arrow_rounded),
              label: Text('继续看 ${clipTime(next.integer('ms'))}'),
            ),
          );
        }
        return const Center(child: Text('当前列表没有选中候选。', style: _small));
      }
      final failed = retryFrame;
      if (input == null && !busy && failed != null) {
        return Center(
          child: FilledButton.tonalIcon(
            key: const Key('retry-original-frame'),
            onPressed: () => run(
              '重新读取原帧',
              () => showFrame(pts: failed.pts, fallback: failed.ms),
            ),
            icon: const Icon(Icons.refresh),
            label: const Text('未能读取这帧，点此重试'),
          ),
        );
      }
      return const ColoredBox(
        color: Colors.black26,
        child: Center(child: Text('正在读取原帧', style: _small)),
      );
    }
    final marks = <FrameMark>[];
    if (input != null) {
      final boxes = input!['boxes'] as List;
      final choices = input!.rows('choices');
      for (var i = 0; i < boxes.length; i++) {
        final advice = i < choices.length ? choices[i] : null;
        final selected = pickedHoops.contains(i);
        final main = advice?['role'] == 'suggested';
        final role = selected ? '已选主框' : _roleNames[advice?['role']] ?? '篮筐';
        final color = selected
            ? _green
            : main
            ? _orange
            : _blue;
        if (!correcting &&
            advice != null &&
            (selected || main && pickedHoops.isEmpty)) {
          marks.add(
            FrameMark(advice.numbers('search'), '分析区', color, dashed: true),
          );
        }
        marks.add(
          FrameMark(
            (boxes[i] as List).cast<num>().map((x) => x.toDouble()).toList(),
            '$role ${i + 1}',
            color,
          ),
        );
      }
      if (hint != null) {
        final x = hint!.number('x') * w,
            y = hint!.number('y') * h,
            s = rimWidth * w;
        marks.add(
          FrameMark(
            [x - s / 2, y - .22 * s, x + s / 2, y + .78 * s],
            '点选',
            _orange,
          ),
        );
      }
    } else if (hoop != null && showing == hoop!['pts']) {
      marks.add(FrameMark(hoop!.numbers('search'), '分析区', _blue, dashed: true));
      marks.add(
        FrameMark(hoop!.numbers('box'), hoop!.str('id').toUpperCase(), _orange),
      );
    } else if (current != null) {
      if (showing == current!['pts']) {
        marks.add(
          FrameMark(
            current!.numbers('box'),
            current!.str('hoop').toUpperCase(),
            _orange,
          ),
        );
      }
      if (shot != null && showing == shot!['pts']) {
        marks.add(FrameMark(shot!.numbers('box'), '可能出手', _green));
      }
      if (shot == null && current!['ballReplay'] != null) {
        final cue = current!.sub('ballReplay');
        if (showing == cue['pts']) {
          marks.add(FrameMark(cue.numbers('box'), '球', _orange, circle: true));
        }
      }
      if (current!['aim'] != null) {
        final x = current!.number('aim') * w;
        marks.add(
          FrameMark(
            [x - 2, 0, x + 2, h.toDouble()],
            '竖屏中心',
            _blue,
            dashed: true,
          ),
        );
      }
    }
    return FrameSurface(
      width: w,
      height: h,
      bytes: image!,
      marks: marks,
      tap: input != null && correcting
          ? (p) {
              refresh(
                () => hint = {
                  'pts': showing,
                  'x': p.dx,
                  'y': p.dy,
                  'width': rimWidth,
                },
              );
            }
          : input != null &&
                input!.rows('choices').any((h) => h.yes('selectable'))
          ? pointAtHoop
          : aiming && current != null
          ? (p) {
              unawaited(
                edit({
                  'type': 'review',
                  'event': selected,
                  'aim': p.dx,
                }),
              );
            }
          : null,
    );
  }

  Widget importBar() => _card(
    Row(
      children: [
        _badge(clipTime(showingMs ?? 0), _blue),
        _gap,
        Expanded(
          child: Text(
            correcting
                ? '在画面中点篮圈中心，再调整宽度。'
                : input!.rows('choices').any((h) => h.yes('selectable'))
                ? '点实线框选主框。虚线是建议分析区。'
                : '分析时会持续查找完整篮筐。',
            style: _small,
          ),
        ),
        TextButton.icon(
          onPressed: () => play(
            input!.str('path'),
            showingMs ?? 0,
            end: math.min((showingMs ?? 0) + 8000, duration),
          ),
          icon: const Icon(Icons.play_circle_outline),
          label: const Text('试看'),
        ),
      ],
    ),
    padding: const EdgeInsets.symmetric(vertical: 6, horizontal: 14),
  );

  Widget setup() {
    final v = input!;
    final count = (v['boxes'] as List).length;
    final choices = v
        .rows('choices')
        .where((h) => h.yes('selectable'))
        .toList();
    final provider = _devices(v.sub('detector'));
    return _card(
      Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Expanded(
            child: ListView(
              children: [
                const Text('分析范围', style: _heading),
                _gap,
                Text(
                  '${v.integer('width')} × ${v.integer('height')}    ·    ${clipTime(duration)}    ·    $provider',
                  style: _small,
                ),
                const SizedBox(height: 22),
                Row(
                  children: [
                    Expanded(child: _timeField(begin, '开始')),
                    _gap,
                    Expanded(child: _timeField(end, '结束')),
                  ],
                ),
                _gap,
                Wrap(
                  spacing: 6,
                  runSpacing: 4,
                  children: [
                    OutlinedButton(
                      onPressed: () => inspect(v.str('path'), seek: true),
                      child: const Text('更新预览'),
                    ),
                    TextButton(
                      onPressed: () {
                        try {
                          end.text = clipTime(
                            math.min(duration, readTime(begin.text) + 30000),
                          );
                        } on FormatException catch (e) {
                          say(e.message);
                        }
                      },
                      child: const Text('取 30 秒'),
                    ),
                    TextButton(
                      onPressed: () {
                        begin.text = '00:00';
                        end.text = clipTime(duration);
                        if (v.integer('start') != 0) {
                          unawaited(inspect(v.str('path'), seek: true, at: 0));
                        }
                      },
                      child: const Text('整场'),
                    ),
                  ],
                ),
                _gap,
                const Text('默认分析整场。找到投篮后可边看初剪边等分组，也可以只选一段。', style: _small),
                const SizedBox(height: 20),
                const Divider(),
                const SizedBox(height: 18),
                Text('当前画面找到 $count 个篮筐', style: _heading),
                _gap,
                if (!correcting && choices.isNotEmpty) ...[
                  Text(
                    pickedHoops.isEmpty
                        ? '先点下方编号，选中比赛用的篮筐。也可识别后再选。'
                        : '已选 ${pickedHoops.length} 个主框。核对绿色标记后，点下方开始识别。',
                    style: _small.copyWith(
                      color: pickedHoops.isEmpty ? _text : _green,
                    ),
                  ),
                  _gap,
                  Wrap(
                    spacing: 6,
                    runSpacing: 4,
                    children: [
                      for (final item in choices)
                        FilterChip(
                          key: ValueKey(
                            "preview-hoop-${item.integer('index')}",
                          ),
                          selected: pickedHoops.contains(item.integer('index')),
                          onSelected: (_) =>
                              togglePreview(item.integer('index')),
                          label: Text(
                            "${item.integer('index') + 1} · ${pickedHoops.contains(item.integer('index')) ? '已选主框' : _roleNames[item['role']] ?? '待选'}",
                          ),
                        ),
                    ],
                  ),
                ] else if (!correcting)
                  const Text('可先分析，等机位稳定后再确认主框。', style: _small),
                _gap,
                Align(
                  alignment: Alignment.centerLeft,
                  child: OutlinedButton.icon(
                    onPressed: () => refresh(() {
                      correcting = !correcting;
                      if (correcting) pickedHoops.clear();
                      if (!correcting) hint = null;
                    }),
                    icon: Icon(
                      correcting
                          ? Icons.close
                          : Icons.add_location_alt_outlined,
                      size: 18,
                    ),
                    label: Text(correcting ? '取消补框' : '漏了篮筐？点选补框'),
                  ),
                ),
                if (correcting) ...[
                  _gap,
                  Text(
                    hint == null
                        ? '点一下左侧画面的篮圈中心。'
                        : '篮圈宽度约 ${(rimWidth * v.integer('width')).round()} 像素',
                    style: _small,
                  ),
                  Slider(
                    value: rimWidth,
                    min: .009,
                    max: .14,
                    onChanged: (v) => refresh(() {
                      rimWidth = v;
                      hint?['width'] = v;
                    }),
                  ),
                ],
                if (!v.yes('square'))
                  const Text(
                    '录像像素比例未声明。将使用原始像素观察穿网，画幅仍需核实。',
                    style: TextStyle(color: _orange),
                  ),
                if (!personModel)
                  const Text(
                    '未找到人物模型，仅进行进球识别。',
                    style: TextStyle(color: _orange),
                  ),
              ],
            ),
          ),
          const SizedBox(height: 12),
          FilledButton.icon(
            onPressed: analyze,
            icon: const Icon(Icons.play_arrow_rounded),
            label: const Text('开始识别进球'),
          ),
        ],
      ),
    );
  }
}
