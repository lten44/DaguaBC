part of 'auto_game_studio.dart';

const _answers = {'made': '进了', 'missed': '没进', 'unclear': '看不清'};

class _FrameNotes extends StatefulWidget {
  const _FrameNotes({
    required this.bridge,
    this.event,
    this.initialPts,
    this.queue = FrameQueue.outcome,
  });
  final GameBridge bridge;
  final Json? event;
  final int? initialPts;
  final FrameQueue queue;
  @override
  State<_FrameNotes> createState() => _FrameNotesState();
}

class _FrameNotesState extends State<_FrameNotes> {
  final input = TextEditingController();
  final writing = FocusNode();
  late final AppLifecycleListener lifecycle;
  List<String> labels = [];
  final completed = <String>{};
  Json tasks = {};
  String filename = '';
  String digest = '';
  bool hasSupplement = false, supplement = false;
  String label = '', message = '', error = '';
  Json? clip, visible, draft;
  ui.Image? picture;
  int target = 0;
  int? drag;
  double progress = 0, speed = .25;
  bool busy = false,
      reading = false,
      circling = false,
      showMarks = true,
      playing = false;
  Timer? timer;
  bool get standalone => widget.event == null;
  bool get challenge => widget.queue == FrameQueue.challenge;
  bool get shooter => challenge
      ? tasks[label] == 'shooter'
      : widget.queue == FrameQueue.shooter;
  bool get answered => shooter
      ? state.rows('marks').isNotEmpty || state.yes('unclearPerson')
      : state.str('verdict') != 'unmarked';

  void _trackAnswer() {
    if (!challenge) return;
    if (answered) {
      completed.add(label);
    } else {
      completed.remove(label);
    }
  }

  String get detail => shooter ? '出手局部' : '篮圈';
  bool get ready =>
      picture != null && visible != null && !busy && !reading && error.isEmpty;
  bool get free => ready && draft == null;
  Json get meta => clip!.sub('source');
  Json get state => clip!.sub('state');
  List<int> get times => (meta['times']! as List).cast<int>();
  int get index => visible?.integer('index') ?? 0;
  bool get zoom => clip!.yes('zoom');
  Rect get original => zoom
      ? Rect.fromLTWH(
          meta.numbers('focus')[0],
          meta.numbers('focus')[1],
          meta.numbers('focus')[2],
          meta.numbers('focus')[3],
        )
      : Rect.fromLTWH(0, 0, meta.number('width'), meta.number('height'));

  @override
  void initState() {
    super.initState();
    lifecycle = AppLifecycleListener(onExitRequested: _exit);
    HardwareKeyboard.instance.addHandler(_keys);
    unawaited(_open());
  }

  Future<AppExitResponse> _exit() async {
    if (draft != null || (busy && message == '正在保存')) {
      _notice('标注还没保存。请先保存或取消，再关闭窗口。');
      return AppExitResponse.cancel;
    }
    return AppExitResponse.exit;
  }

  @override
  void dispose() {
    lifecycle.dispose();
    HardwareKeyboard.instance.removeHandler(_keys);
    timer?.cancel();
    picture?.dispose();
    input.dispose();
    writing.dispose();
    if (standalone) widget.bridge.close();
    super.dispose();
  }

  void _notice(String s) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..clearSnackBars()
      ..showSnackBar(SnackBar(content: Text(s)));
  }

  bool _keys(KeyEvent event) {
    if (!mounted ||
        ModalRoute.of(context)?.isCurrent != true ||
        event is KeyUpEvent) {
      return false;
    }
    final k = event.logicalKey;
    if (draft != null) {
      if (k == LogicalKeyboardKey.escape && !busy) {
        _cancel();
        return true;
      }
      return false;
    }
    if (busy || clip == null || error.isNotEmpty) return false;
    if (k == LogicalKeyboardKey.arrowLeft ||
        k == LogicalKeyboardKey.arrowRight) {
      _seek(target + (k == LogicalKeyboardKey.arrowLeft ? -1 : 1));
      return true;
    }
    if (event is KeyRepeatEvent) return false;
    final keys = HardwareKeyboard.instance;
    if (keys.isControlPressed) {
      if (k == LogicalKeyboardKey.keyZ || k == LogicalKeyboardKey.keyY) {
        final undo = k == LogicalKeyboardKey.keyZ && !keys.isShiftPressed;
        if (free && state.yes(undo ? 'canUndo' : 'canRedo')) {
          _save({'type': undo ? 'undo' : 'redo'});
        }
        return true;
      }
      return false;
    }
    if (k == LogicalKeyboardKey.space) {
      _play();
    } else if (k == LogicalKeyboardKey.keyC) {
      _arm();
    } else if (k == LogicalKeyboardKey.escape && circling) {
      setState(() => circling = false);
    } else if (k == LogicalKeyboardKey.keyF && free && meta['focus'] != null) {
      _open(toggle: true);
    } else if (k == LogicalKeyboardKey.home) {
      _seek(times.indexOf(meta.integer('anchor')));
    } else {
      return false;
    }
    return true;
  }

  void _progress(String s, double f) {
    if (mounted) {
      setState(() {
        message = s == 'fingerprint' ? '核对原录像，首次打开需要一点时间' : '读取原帧';
        progress = f;
      });
    }
  }

  Future<void> _open({
    String? next,
    bool toggle = false,
    int? at,
    bool? switchTo,
  }) async {
    if (busy || reading || draft != null) return;
    _stop();
    final keep = at ?? index;
    setState(() {
      busy = true;
      circling = false;
      error = '';
      message = '读取选段';
      progress = 0;
      visible = null;
      if (switchTo != null) {
        clip = null;
        labels = [];
        completed.clear();
        tasks = {};
        filename = digest = label = '';
        supplement = switchTo;
        input.clear();
      }
      if (next != null) label = next;
    });
    try {
      if (standalone && labels.isEmpty) {
        final list = await widget.bridge.call('note_queue', {
          'purpose': widget.queue.name,
          if (supplement) 'supplement': true,
        });
        if (!mounted) return;
        if ((list['purpose'] ?? 'outcome') != widget.queue.name) {
          throw const LocalFailure('标注用途不符，请重新打开对应的开发版。');
        }
        final names = (list['labels']! as List).cast<String>();
        if (challenge) {
          if (list.yes('supplement') != supplement) {
            throw const LocalFailure('选段组与录像不符，请重新打开。');
          }
          hasSupplement = list.yes('hasSupplement');
          digest = list.str('digest');
          tasks = list.sub('tasks');
          if (names.any(
            (n) => !const {'shooter', 'outcome'}.contains(tasks[n]),
          )) {
            throw const LocalFailure('选段缺少问题类型。');
          }
          filename = list.str('file');
          if (list['notice'] case final String notice) _notice(notice);
          completed
            ..clear()
            ..addAll((list['completed']! as List).cast<String>());
        }
        labels = names;
        label = labels.firstWhere(
          (n) => !completed.contains(n),
          orElse: () => labels.first,
        );
      }
      final info = await widget.bridge.call(
        toggle ? 'note_mode' : 'note_open',
        toggle
            ? {'clip': clip!['clip'], 'zoom': !zoom}
            : widget.event ?? {'label': label},
        progress: _progress,
      );
      if (!mounted) return;
      final source = info.sub('source');
      if (shooter != (source['purpose'] == 'shooter') ||
          challenge != source.containsKey('challenge') ||
          (standalone && source['label'] != label) ||
          (challenge && source['sha256'] != digest) ||
          (challenge && source['purpose'] != tasks[label])) {
        throw const LocalFailure('选段用途不符，未开放标注。');
      }
      clip = info;
      _trackAnswer();
      if (!toggle) showMarks = true;
      final marks = state.rows('marks');
      final first = marks.isNotEmpty
          ? marks.last.integer('pts')
          : widget.initialPts ?? meta.integer('anchor');
      target = toggle || at != null ? keep : times.indexOf(first);
      if (challenge && !toggle && at == null && marks.isEmpty && !answered) {
        final base = meta.numbers('base');
        final lead =
            (shooter ? 1.15 : (supplement ? 1.35 : .65)) * base[1] / base[0];
        target = times.indexWhere((t) => t >= first - lead);
      }
      if (target < 0 || target >= times.length) {
        target = times.indexOf(meta.integer('anchor'));
      }
      await _fetch(target);
    } on Object catch (e) {
      if (mounted) error = e.toString();
    } finally {
      if (mounted) {
        setState(() {
          busy = false;
          message = '';
        });
      }
    }
  }

  Future<void> _fetch(int i) async {
    final reply = await widget.bridge.call('note_frame', {
      'clip': clip!['clip'],
      'pts': times[i],
      'zoom': zoom,
      'index': i,
    });
    if (!mounted) return;
    if (reply['clip'] != clip!['clip'] ||
        reply['pts'] != times[i] ||
        reply['index'] != i ||
        reply['zoom'] != zoom ||
        reply.str('image').isEmpty) {
      throw const LocalFailure('返回的画面与原帧不一致，请重新打开。');
    }
    final bytes = base64Decode(reply.remove('jpeg')! as String);
    final codec = await ui.instantiateImageCodec(bytes);
    late final ui.FrameInfo info;
    try {
      info = await codec.getNextFrame();
    } finally {
      codec.dispose();
    }
    if (!mounted) {
      info.image.dispose();
      return;
    }
    final old = picture;
    setState(() {
      picture = info.image;
      visible = reply;
    });
    old?.dispose();
  }

  Future<void> _seek(int i, {bool playback = false}) async {
    if (busy || clip == null || draft != null || error.isNotEmpty) return;
    if (!playback) _stop();
    target = i.clamp(0, times.length - 1);
    if (reading) return;
    setState(() => reading = true);
    try {
      while (mounted && target != index) {
        await _fetch(target);
      }
    } on Object catch (e) {
      _stop();
      error = e.toString();
    } finally {
      if (mounted) setState(() => reading = false);
    }
  }

  void _stop() {
    timer?.cancel();
    playing = false;
  }

  void _play() {
    if (playing) {
      setState(_stop);
      return;
    }
    if (!free) return;
    setState(() {
      circling = false;
      playing = true;
    });
    final start = index >= times.length - 1 ? 0 : index;
    final scale = meta.numbers('base');
    final clock = Stopwatch()..start();
    if (start == 0) _seek(0, playback: true);
    timer = Timer.periodic(const Duration(milliseconds: 12), (t) {
      if (!mounted || !playing) {
        t.cancel();
        return;
      }
      final pts =
          times[start] +
          (clock.elapsedMicroseconds * speed * scale[1] / scale.first / 1e6)
              .round();
      var pos = target;
      while (pos + 1 < times.length && times[pos + 1] <= pts) {
        pos++;
      }
      if (pos != target) _seek(pos, playback: true);
      if (pos == times.length - 1) setState(_stop);
    });
  }

  void _arm() {
    if (busy || draft != null) return;
    setState(() {
      _stop();
      circling = !circling;
      showMarks = true;
    });
  }

  void _begin(PointerDownEvent e, Size size) {
    if (!free || !circling || e.buttons != kPrimaryButton) return;
    final src = original;
    final p = e.localPosition;
    setState(() {
      drag = e.pointer;
      draft = {
        'type': 'mark',
        'x': src.left + p.dx * src.width / size.width,
        'y': src.top + p.dy * src.height / size.height,
        'radius': 1.0,
        'pts': visible!['pts'],
      };
      input.clear();
    });
  }

  void _move(PointerEvent e, Size size) {
    if (e.pointer != drag || draft == null || busy) return;
    final src = original;
    final point = e.localPosition;
    final c = Offset(
      (draft!.number('x') - src.left) * size.width / src.width,
      (draft!.number('y') - src.top) * size.height / src.height,
    );
    final r = ((c - point).distance * src.width / size.width).clamp(
      1.0,
      src.shortestSide * .84,
    );
    setState(() => draft!['radius'] = r);
  }

  void _complete(PointerUpEvent e, Size size) {
    if (e.pointer != drag || draft == null) return;
    _move(e, size);
    setState(() {
      if (draft!.number('radius') < 4) {
        draft!['radius'] = original.shortestSide * .046;
      }
      circling = false;
      drag = null;
    });
    writing.requestFocus();
  }

  void _cancel() {
    writing.unfocus();
    input.clear();
    setState(() {
      drag = null;
      draft = null;
      circling = false;
    });
  }

  void _comment() {
    setState(() {
      _stop();
      circling = false;
      input.text = state.str('note');
      draft = {'type': 'judge', 'verdict': state['verdict']};
    });
    writing.requestFocus();
  }

  Future<void> _save(Json action) async {
    if (!ready || drag != null) return;
    setState(() {
      _stop();
      busy = true;
      message = '正在保存';
    });
    try {
      final response = await widget.bridge.call('note_save', {
        ...visible!,
        'revision': state['revision'],
        'action': action,
      });
      if (!mounted) return;
      if (response.integer('revision') != state.integer('revision') + 1) {
        throw const LocalFailure('保存状态发生变化，请重新打开。');
      }
      clip!['state'] = response;
      _trackAnswer();
      _cancel();
    } on Object catch (e) {
      _notice('标注未确认保存，${e.toString()}');
    } finally {
      if (mounted) {
        setState(() {
          busy = false;
          message = '';
        });
      }
    }
  }

  Widget _stage() {
    final src = original;
    final marks = showMarks
        ? state.rows('marks').where((m) => m['pts'] == visible!['pts']).toList()
        : <Json>[];
    if (draft?['type'] == 'mark') marks.add({...draft!, 'text': input.text});
    return ColoredBox(
      color: const Color(0xff06090e),
      child: Center(
        child: AspectRatio(
          aspectRatio: src.width / src.height,
          child: LayoutBuilder(
            builder: (context, box) {
              final size = box.biggest;
              return MouseRegion(
                cursor: circling
                    ? SystemMouseCursors.precise
                    : SystemMouseCursors.basic,
                child: Listener(
                  key: const Key('sourceCanvas'),
                  behavior: HitTestBehavior.opaque,
                  onPointerDown: (e) => _begin(e, size),
                  onPointerMove: (e) => _move(e, size),
                  onPointerUp: (e) => _complete(e, size),
                  onPointerCancel: (e) {
                    if (e.pointer == drag) _cancel();
                  },
                  child: CustomPaint(
                    foregroundPainter: _EvidenceInk(src, marks),
                    child: RawImage(
                      image: picture,
                      fit: BoxFit.fill,
                      filterQuality: FilterQuality.medium,
                    ),
                  ),
                ),
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _nav() {
    final freeze = draft != null || busy;
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        Row(
          children: [
            Text(
              clipTime(visible!.integer('ms')),
              style: const TextStyle(
                color: _blue,
                fontSize: 16,
                fontWeight: FontWeight.w600,
              ),
            ),
            Expanded(
              child: Slider(
                value: index.toDouble(),
                min: 0,
                max: math.max(1, times.length - 1).toDouble(),
                activeColor: _orange,
                onChanged: freeze || times.length < 2
                    ? null
                    : (v) => _seek(v.round()),
              ),
            ),
            Text('第 ${index + 1} / ${times.length} 帧', style: _small),
          ],
        ),
        Row(
          children: [
            IconButton.filled(
              tooltip: playing ? '暂停 · 空格' : '播放 · 空格',
              key: const Key('playNotes'),
              onPressed: freeze ? null : _play,
              icon: Icon(playing ? Icons.pause : Icons.play_arrow),
            ),
            _gap,
            IconButton(
              tooltip: '上一帧 · ←',
              key: const Key('prevFrame'),
              onPressed: freeze || target == 0 ? null : () => _seek(target - 1),
              icon: const Icon(Icons.skip_previous_outlined),
            ),
            IconButton(
              tooltip: '下一帧 · →',
              key: const Key('nextFrame'),
              onPressed: freeze || target == times.length - 1
                  ? null
                  : () => _seek(target + 1),
              icon: const Icon(Icons.skip_next_outlined),
            ),
            TextButton(
              onPressed: freeze
                  ? null
                  : () => _seek(times.indexOf(meta.integer('anchor'))),
              child: const Text('回到关键帧'),
            ),
            const Spacer(),
            for (final rate in [.25, .5, 1.0])
              TextButton(
                style: TextButton.styleFrom(
                  foregroundColor: speed == rate ? _orange : _sub,
                  minimumSize: const Size(48, 40),
                  padding: const EdgeInsets.symmetric(horizontal: 5),
                ),
                onPressed: freeze
                    ? null
                    : () {
                        setState(() {
                          _stop();
                          speed = rate;
                        });
                      },
                child: Text(rate == 1 ? '原速' : '$rate×'),
              ),
            if (meta['focus'] != null)
              TextButton.icon(
                key: const Key('toggleView'),
                onPressed: free ? () => _open(toggle: true) : null,
                icon: Icon(zoom ? Icons.fullscreen : Icons.zoom_in, size: 18),
                label: Text(
                  zoom
                      ? '看全景'
                      : shooter
                      ? '看出手局部'
                      : '放大篮圈',
                ),
              ),
          ],
        ),
      ],
    );
  }

  Widget _editor() {
    final mark = draft!['type'] == 'mark';
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(mark ? '给圈写标注' : '判断依据', style: _heading),
        _gap,
        TextField(
          key: const Key('frameText'),
          controller: input,
          focusNode: writing,
          enabled: !busy,
          maxLength: 180,
          textInputAction: TextInputAction.done,
          decoration: InputDecoration(
            hintText: shooter
                ? '可填位置或动作，回车保存'
                : mark
                ? '可以只画圈，回车保存'
                : '这球怎么看出来的？',
          ),
          onChanged: (_) => setState(() {}),
          onSubmitted: (_) => _save({...draft!, 'text': input.text}),
        ),
        Row(
          children: [
            Expanded(
              child: FilledButton(
                key: const Key('saveNote'),
                onPressed: busy
                    ? null
                    : () => _save({...draft!, 'text': input.text}),
                child: const Text('保存标注'),
              ),
            ),
            _gap,
            TextButton(
              onPressed: busy ? null : _cancel,
              child: const Text('取消'),
            ),
          ],
        ),
      ],
    );
  }

  Widget _side() {
    final marks = state.rows('marks');
    final hasNotes =
        answered || marks.isNotEmpty || state.str('note').isNotEmpty;
    final editing = draft != null && drag == null;
    return Container(
      decoration: BoxDecoration(
        color: _panel,
        borderRadius: _radius,
        border: Border.all(color: _line),
      ),
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Text(shooter ? '谁出的手？' : '这球进了吗？', style: _heading),
              const Spacer(),
              if (busy)
                const Text('正在保存', style: _small)
              else if (draft != null)
                const Text('尚未保存', style: _small)
              else if (challenge && hasNotes && !answered)
                const Text('标注已存，待判断', style: _small)
              else if (hasNotes)
                const Text(
                  '已存本机',
                  style: TextStyle(fontSize: 12, color: _green),
                )
              else
                const Text('未标注', style: _small),
            ],
          ),
          _gap,
          if (shooter) ...[
            const Text('按 C 圈出手球员。多人重叠时，可写明前后位置或出手动作。', style: _small),
            if (!editing && marks.isEmpty)
              OutlinedButton(
                key: const Key('unclear-person'),
                onPressed: free && !state.yes('unclearPerson')
                    ? () => _save({'type': 'unclear_person'})
                    : null,
                child: Text(
                  state.yes('unclearPerson') ? '已记录 · 看不清' : '看不清出手人',
                ),
              ),
          ] else
            Row(
              children: [
                for (final choice in _answers.entries)
                  Expanded(
                    child: Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 2),
                      child: OutlinedButton(
                        key: Key('answer-${choice.key}'),
                        style: OutlinedButton.styleFrom(
                          padding: EdgeInsets.zero,
                          side: BorderSide(
                            color: state['verdict'] == choice.key
                                ? _orange
                                : _line,
                          ),
                          backgroundColor: state['verdict'] == choice.key
                              ? _orange
                              : Colors.transparent,
                          foregroundColor: state['verdict'] == choice.key
                              ? _ink
                              : _text,
                        ),
                        onPressed:
                            free &&
                                (!challenge || state['verdict'] != choice.key)
                            ? () => _save({
                                'type': 'judge',
                                'verdict': state['verdict'] == choice.key
                                    ? 'unmarked'
                                    : choice.key,
                                'text': state.str('note'),
                              })
                            : null,
                        child: Text(choice.value),
                      ),
                    ),
                  ),
              ],
            ),
          if (!editing && !shooter)
            TextButton.icon(
              onPressed: free ? _comment : null,
              icon: const Icon(Icons.notes, size: 17),
              label: Text(
                state.str('note').isEmpty ? '补充判断依据' : state.str('note'),
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
              ),
            ),
          const Divider(height: 22),
          if (editing)
            _editor()
          else ...[
            FilledButton.icon(
              key: const Key('armCircle'),
              onPressed: draft == null && !busy ? _arm : null,
              style: FilledButton.styleFrom(
                backgroundColor: circling ? _green : _orange,
              ),
              icon: Icon(
                circling ? Icons.close : Icons.circle_outlined,
                size: 19,
              ),
              label: Text(circling ? '取消画圈    Esc' : '画圈标注    C'),
            ),
            _gap,
            Text(
              circling
                  ? '从圈的中心往外拖，松开写字。'
                  : '左右键逐帧 · 空格播放或暂停\n按 C 从中心拖圈，按 F 切换全景。',
              style: _small.copyWith(color: circling ? _green : _sub),
            ),
          ],
          const Divider(height: 25),
          Row(
            children: [
              Text(
                '画面标注  ${marks.length}',
                style: const TextStyle(fontWeight: FontWeight.w600),
              ),
              const Spacer(),
              IconButton(
                tooltip: showMarks ? '暂时隐藏标注' : '显示标注',
                onPressed: draft == null
                    ? () => setState(() => showMarks = !showMarks)
                    : null,
                icon: Icon(
                  showMarks
                      ? Icons.visibility_outlined
                      : Icons.visibility_off_outlined,
                  size: 19,
                ),
              ),
              IconButton(
                tooltip: '撤销 · Ctrl+Z',
                key: const Key('undoNote'),
                onPressed: free && state.yes('canUndo')
                    ? () => _save({'type': 'undo'})
                    : null,
                icon: const Icon(Icons.undo, size: 19),
              ),
              IconButton(
                tooltip: '恢复 · Ctrl+Y',
                key: const Key('redoNote'),
                onPressed: free && state.yes('canRedo')
                    ? () => _save({'type': 'redo'})
                    : null,
                icon: const Icon(Icons.redo, size: 19),
              ),
            ],
          ),
          Expanded(
            child: marks.isEmpty
                ? Align(
                    alignment: Alignment.topLeft,
                    child: Padding(
                      padding: const EdgeInsets.only(top: 8),
                      child: Text(
                        challenge && answered
                            ? '已记录。可切换到其他片段，也可以直接关闭。'
                            : shooter
                            ? '回车保存。看到「已存本机」后即可关闭。'
                            : '可以只判断进没进，也可以指出关键的一帧。',
                        style: _small,
                      ),
                    ),
                  )
                : ListView(
                    children: [
                      for (final mark in marks.reversed)
                        Material(
                          type: MaterialType.transparency,
                          child: ListTile(
                            dense: true,
                            contentPadding: EdgeInsets.zero,
                            selected: mark['pts'] == visible!['pts'],
                            title: Text(
                              mark.str('text').isEmpty
                                  ? '画圈'
                                  : mark.str('text'),
                              maxLines: 2,
                              overflow: TextOverflow.ellipsis,
                            ),
                            subtitle: Text(
                              '第 ${mark.integer('index') + 1} 帧  ·  ${mark.yes('zoom') ? detail : '全景'}',
                            ),
                            onTap: !free
                                ? null
                                : () {
                                    setState(() => showMarks = true);
                                    if (mark.yes('zoom') != zoom) {
                                      _open(
                                        toggle: true,
                                        at: mark.integer('index'),
                                      );
                                    } else {
                                      _seek(mark.integer('index'));
                                    }
                                  },
                            trailing: IconButton(
                              tooltip: '移除这个圈',
                              onPressed: free
                                  ? () => _save({
                                      'type': 'remove',
                                      'mark': mark['id'],
                                    })
                                  : null,
                              icon: const Icon(Icons.close, size: 17),
                            ),
                          ),
                        ),
                    ],
                  ),
          ),
          if (challenge && !hasSupplement)
            Text(
              filename,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: _small,
            ),
          const Text('只保存在本机，不改变确认结果和球员归属。', style: _small),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: standalone,
      child: Scaffold(
        body: SafeArea(
          child: Padding(
            padding: _pad,
            child: Column(
              children: [
                if (challenge && hasSupplement)
                  Row(
                    children: [
                      for (final more in [false, true])
                        Padding(
                          padding: const EdgeInsets.only(right: 8),
                          child: ChoiceChip(
                            key: Key(more ? 'moreClips' : 'firstClips'),
                            label: Text(more ? '补充题（选答）' : '第一组'),
                            selected: supplement == more,
                            onSelected:
                                busy ||
                                    reading ||
                                    draft != null ||
                                    supplement == more
                                ? null
                                : (_) => _open(switchTo: more),
                          ),
                        ),
                      Expanded(
                        child: Text(
                          filename,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: _small,
                        ),
                      ),
                    ],
                  ),
                Row(
                  children: [
                    if (!standalone)
                      IconButton(
                        tooltip: '返回复核',
                        onPressed: busy || reading || draft != null
                            ? null
                            : () async {
                                _stop();
                                setState(() => busy = true);
                                try {
                                  await widget.bridge.call('note_close', {});
                                } finally {
                                  if (context.mounted) {
                                    Navigator.of(context).pop();
                                  }
                                }
                              },
                        icon: const Icon(Icons.arrow_back),
                      ),
                    const Icon(
                      Icons.center_focus_strong_outlined,
                      color: _orange,
                    ),
                    _gap,
                    Text(
                      challenge
                          ? '疑难球  ${completed.length}/${labels.length}'
                          : shooter
                          ? '逐帧圈出手球员'
                          : '逐帧标注',
                      style: _heading,
                    ),
                    const SizedBox(width: 18),
                    Expanded(
                      child: SingleChildScrollView(
                        scrollDirection: Axis.horizontal,
                        child: Row(
                          children: [
                            for (final name in labels) ...[
                              if (challenge &&
                                  (name == labels.first ||
                                      tasks[name] !=
                                          tasks[labels[labels.indexOf(name) -
                                              1]]))
                                Padding(
                                  padding: const EdgeInsets.only(
                                    left: 4,
                                    right: 8,
                                  ),
                                  child: Text(
                                    tasks[name] == 'shooter' ? '射手' : '进球',
                                    style: _small,
                                  ),
                                ),
                              Padding(
                                padding: const EdgeInsets.only(right: 5),
                                child: ChoiceChip(
                                  key: Key('clip-$name'),
                                  label: challenge
                                      ? Row(
                                          mainAxisSize: MainAxisSize.min,
                                          children: [
                                            Text(name),
                                            const SizedBox(width: 2),
                                            SizedBox(
                                              width: 16,
                                              child: completed.contains(name)
                                                  ? const Icon(
                                                      Icons.check,
                                                      size: 16,
                                                      semanticLabel: '已答',
                                                    )
                                                  : null,
                                            ),
                                          ],
                                        )
                                      : Text('$name 球'),
                                  labelPadding: challenge
                                      ? EdgeInsets.zero
                                      : null,
                                  selected: label == name,
                                  showCheckmark: false,
                                  onSelected:
                                      busy ||
                                          reading ||
                                          draft != null ||
                                          label == name
                                      ? null
                                      : (_) => _open(next: name),
                                ),
                              ),
                            ],
                          ],
                        ),
                      ),
                    ),
                    if (visible != null)
                      Text(
                        reading
                            ? '定位原帧…'
                            : '${challenge ? '文件时间' : '原录像时间'}  ${clipTime(visible!.integer('ms'))}',
                        style: _small,
                      ),
                  ],
                ),
                const SizedBox(height: 16),
                Expanded(
                  child: error.isNotEmpty
                      ? Center(
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Text(error),
                              _gap,
                              FilledButton(
                                onPressed: () => _open(),
                                child: const Text('重新打开'),
                              ),
                            ],
                          ),
                        )
                      : visible == null
                      ? Center(
                          child: SizedBox(
                            width: 340,
                            child: Column(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(message, style: _heading),
                                _gap,
                                LinearProgressIndicator(
                                  value: progress > 0 ? progress : null,
                                ),
                                _gap,
                                Text(
                                  progress == 0
                                      ? '读取本机画面'
                                      : '${(100 * progress).round()}%',
                                  style: _small,
                                ),
                              ],
                            ),
                          ),
                        )
                      : Row(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            Expanded(
                              child: Column(
                                children: [
                                  Expanded(
                                    child: ClipRRect(
                                      borderRadius: _radius,
                                      child: _stage(),
                                    ),
                                  ),
                                  _nav(),
                                ],
                              ),
                            ),
                            const SizedBox(width: 16),
                            SizedBox(width: 320, child: _side()),
                          ],
                        ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _EvidenceInk extends CustomPainter {
  const _EvidenceInk(this.src, this.marks);
  final Rect src;
  final List<Json> marks;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.clipRect(Offset.zero & size);
    final scale = size.width / src.width;
    for (final m in marks) {
      final c = Offset(
        (m.number('x') - src.left) * scale,
        (m.number('y') - src.top) * scale,
      );
      final radius = m.number('radius') * scale;
      if (!Rect.fromCircle(
        center: c,
        radius: radius,
      ).overlaps(Offset.zero & size)) {
        continue;
      }
      canvas.drawCircle(
        c,
        radius,
        Paint()
          ..style = PaintingStyle.stroke
          ..color = Colors.black87
          ..strokeWidth = 5,
      );
      canvas.drawCircle(
        c,
        radius,
        Paint()
          ..style = PaintingStyle.stroke
          ..color = _orange
          ..strokeWidth = 3,
      );
      if (m.str('text').trim().isEmpty) continue;
      final text = TextPainter(
        text: TextSpan(
          text: m.str('text'),
          style: const TextStyle(
            fontFamily: 'Microsoft YaHei UI',
            color: Colors.white,
            fontSize: 14,
            fontWeight: FontWeight.w600,
          ),
        ),
        textDirection: TextDirection.ltr,
        maxLines: 3,
        ellipsis: '…',
      )..layout(maxWidth: math.min(240, math.max(1, size.width - 30)));
      final top = c.dy - radius - text.height - 15;
      final pos = Offset(
        (c.dx - text.width / 2)
            .clamp(8.0, math.max(8, size.width - text.width - 8))
            .toDouble(),
        (top > 7 ? top : c.dy + radius + 14)
            .clamp(7.0, math.max(7, size.height - text.height - 7))
            .toDouble(),
      );
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          (pos & text.size).inflate(6),
          const Radius.circular(6),
        ),
        Paint()..color = const Color(0xea101823),
      );
      text.paint(canvas, pos);
      text.dispose();
    }
  }

  @override
  bool shouldRepaint(_EvidenceInk old) => src != old.src || marks != old.marks;
}
