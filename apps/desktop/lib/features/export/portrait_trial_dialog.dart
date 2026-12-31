import 'dart:async';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:bhe_l10n/bhe_l10n.dart';
import 'package:media_kit/media_kit.dart';
import 'package:media_kit_video/media_kit_video.dart';

import '../../core/engine_client.dart';
import '../../core/engine_session.dart';

/// Preview and confirm the portrait (9:16) framing of a player highlight.
///
/// Playback renders the same crop filter that export uses.
class PortraitTrialDialog extends StatefulWidget {
  const PortraitTrialDialog({
    super.key,
    required this.engine,
    required this.projectRoot,
    this.playerIds,
    this.includeUnassigned,
    this.previewFraming,
  });

  final EngineSession engine;
  final String projectRoot;
  final List<String>? playerIds;
  final bool? includeUnassigned;
  final String? previewFraming;

  @override
  State<PortraitTrialDialog> createState() => _PortraitTrialDialogState();
}

enum _Framing { shooter, ball }

class _PortraitTrialDialogState extends State<PortraitTrialDialog> {
  List<JsonMap> _clips = [];
  final Map<String, JsonMap> _plans = {};
  final Map<String, JsonMap> _tracks = {};
  JsonMap? _selected;
  JsonMap? _frame;
  int _time = 0;
  bool _preparing = true;
  bool _working = false;
  bool _needsModel = false;
  bool _empty = false;
  String? _error;
  String? _notice;
  _Framing _framing = _Framing.shooter;

  // Bumped on every request that can change the preview. A late answer from an
  // older request is dropped so it cannot overwrite the current settings.
  int _generation = 0;

  String _id(JsonMap clip) => clip['id'] as String;
  int _event(JsonMap clip) => clip['event_time_ms'] as int;
  int _start(JsonMap clip) => clip['review_start_ms'] as int;
  int _end(JsonMap clip) => clip['review_end_ms'] as int;
  String? _status(JsonMap clip) => _plans[_id(clip)]?['status'] as String?;
  bool _ready(JsonMap clip) =>
      const {'auto', 'manual', 'ball'}.contains(_status(clip));
  bool get _previewOnly => widget.previewFraming != null;
  bool get _canIdentify => widget.previewFraming == 'portrait_shooter_trial';
  String get _previewTitle => switch (widget.previewFraming) {
    'original' => '横屏预览',
    'portrait_916' => '竖屏预览 · 跟球',
    _ => '竖屏构图 · 人物居中',
  };
  bool get _canConfirm =>
      !_preparing && _clips.isNotEmpty && _clips.every(_ready);

  @override
  void initState() {
    super.initState();
    _prepare();
  }

  Future<JsonMap> _request(String command, [JsonMap data = const {}]) =>
      widget.engine.client.request('portrait_trial_$command', {
        'project_root': widget.projectRoot,
        ...data,
      });

  Future<void> _prepare({bool downloadModel = false}) async {
    final generation = ++_generation;
    setState(() {
      _preparing = true;
      _error = null;
      _notice = null;
      _needsModel = false;
    });
    try {
      final result = await _request('list', {
        if (widget.playerIds != null) 'player_ids': widget.playerIds,
        if (widget.includeUnassigned != null)
          'include_unassigned': widget.includeUnassigned,
      });
      if (!mounted || generation != _generation) return;
      final clips = (result['clips'] as List).cast<JsonMap>();
      setState(() {
        _clips = clips;
        _empty = clips.isEmpty;
        _plans.clear();
        _tracks.clear();
        _selected = null;
        _frame = null;
      });
      if (clips.isEmpty) {
        setState(() => _preparing = false);
        return;
      }
      if (_previewOnly) {
        setState(() => _preparing = false);
        await _open(clips.first);
        return;
      }
      for (final clip in clips) {
        final plan = await _request('prepare', {
          'candidate_id': _id(clip),
          if (downloadModel) 'download_person_model': true,
        });
        if (!mounted || generation != _generation) return;
        setState(() => _plans[_id(clip)] = plan);
      }
      if (!mounted || generation != _generation) return;
      setState(() => _preparing = false);
      await _open(
        clips.firstWhere(
          (clip) => _status(clip) == 'pending',
          orElse: () => clips.first,
        ),
      );
    } catch (error) {
      if (!mounted || generation != _generation) return;
      setState(() {
        _preparing = false;
        _needsModel =
            error is EngineException &&
            {
              'PORTRAIT_MODEL_MISSING',
              'PORTRAIT_MODEL_DOWNLOAD',
            }.contains(error.code);
        _error = error is EngineException ? error.message : error.toString();
      });
    }
  }

  Future<void> _open(JsonMap clip) async {
    final plan = _plans[_id(clip)];
    if (plan == null && !_previewOnly) return;
    final generation = ++_generation;
    final release = (plan?['release_ms'] as int?) ?? _event(clip);
    setState(() {
      _selected = clip;
      _time = release.clamp(
        _start(clip),
        math.max(_start(clip), _end(clip) - 1),
      );
      _frame = null;
      _error = null;
      _notice = null;
      _framing = _status(clip) == 'ball' ? _Framing.ball : _Framing.shooter;
    });
    if (plan != null)
      await Future.wait([_loadTrack(clip, generation), _loadFrame(generation)]);
  }

  Future<void> _loadTrack(JsonMap clip, int generation) async {
    try {
      final track = await _request('track', {'candidate_id': _id(clip)});
      if (!mounted || generation != _generation) return;
      setState(() => _tracks[_id(clip)] = track);
    } catch (error) {
      if (!mounted || generation != _generation) return;
      setState(() => _error = _describe(error));
    }
  }

  Future<void> _loadFrame(int generation) async {
    final clip = _selected;
    if (clip == null) return;
    try {
      final frame = await _request('frame', {
        'candidate_id': _id(clip),
        'time_ms': _time,
      });
      if (!mounted || generation != _generation) return;
      setState(() => _frame = frame);
    } catch (error) {
      if (!mounted || generation != _generation) return;
      setState(() => _error = _describe(error));
    }
  }

  String _describe(Object error) =>
      error is EngineException ? error.message : error.toString();

  Future<JsonMap> _requestPreview(JsonMap clip) => _request('preview', {
    'candidate_id': _id(clip),
    if (_previewOnly) ...{
      'framing': widget.previewFraming,
      'allow_ball_fallback': true,
    },
  });

  Future<void> _identify({bool downloadModel = false}) async {
    final clip = _selected;
    if (clip == null || _working) return;
    setState(() {
      _working = true;
      _error = null;
      _notice = '正在识别出手人…';
      _needsModel = false;
    });
    try {
      final plan = await _request('prepare', {
        'candidate_id': _id(clip),
        if (downloadModel) 'download_person_model': true,
      });
      if (!mounted) return;
      setState(() => _plans[_id(clip)] = plan);
      await _open(clip);
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _error = _describe(error);
        _needsModel =
            error is EngineException &&
            {
              'PORTRAIT_MODEL_MISSING',
              'PORTRAIT_MODEL_DOWNLOAD',
            }.contains(error.code);
      });
    } finally {
      if (mounted)
        setState(() {
          _working = false;
          _notice = null;
        });
    }
  }

  Future<void> _playPreview() async {
    final clip = _selected;
    if (clip == null || _working) return;
    final generation = _generation;
    setState(() {
      _working = true;
      _error = null;
      _notice = '正在生成${widget.previewFraming == 'original' ? '横屏' : '竖屏'}预览…';
    });
    try {
      final result = await _requestPreview(clip);
      if (!mounted || generation != _generation) return;
      final path = result['path'] as String;
      if (!File(path).existsSync()) throw const FileSystemException('预览文件不存在');
      setState(() => _notice = null);
      await showDialog<void>(
        context: context,
        builder: (_) => _PortraitPlayback(
          path: path,
          index: _clips.indexOf(clip),
          count: _clips.length,
          aspectRatio: widget.previewFraming == 'original' ? 16 / 9 : 9 / 16,
          load: (index) async {
            final result = await _requestPreview(_clips[index]);
            return result['path'] as String;
          },
        ),
      );
    } catch (error) {
      if (mounted && generation == _generation) {
        setState(() {
          _notice = null;
          _error = _describe(error);
        });
      }
    } finally {
      if (mounted && generation == _generation)
        setState(() => _working = false);
    }
  }

  Future<void> _seek(int ms) async {
    final clip = _selected;
    if (clip == null) return;
    final generation = ++_generation;
    setState(() {
      _time = ms.clamp(_start(clip), math.max(_start(clip), _end(clip) - 1));
      _notice = null;
    });
    await _loadFrame(generation);
  }

  Future<void> _decide(String choice, [Offset? point, int? at]) async {
    final clip = _selected;
    if (clip == null || _working) return;
    final generation = ++_generation;
    setState(() {
      _working = true;
      _error = null;
      _notice = null;
    });
    try {
      final result = await _request('decide', {
        'candidate_id': _id(clip),
        'choice': choice,
        if (point != null) ...{
          'time_ms': at ?? _time,
          'x': point.dx,
          'y': point.dy,
        },
      });
      if (!mounted || generation != _generation) return;
      setState(() {
        _plans[_id(clip)] = result;
        _framing = choice == 'ball' ? _Framing.ball : _Framing.shooter;
      });
      // Recalculate only what the new choice affects.
      await _loadTrack(clip, generation);
    } catch (error) {
      if (!mounted || generation != _generation) return;
      setState(() => _error = _describe(error));
      return;
    } finally {
      if (mounted && generation == _generation) {
        setState(() => _working = false);
      }
    }
    if (mounted && generation == _generation) {
      await _loadFrame(generation);
    }
  }

  /// Switch this clip between「跟球」and「人物居中」and keep its confirmed pick.
  Future<void> _setFraming(_Framing framing) async {
    if (_framing == framing || _working) return;
    final clip = _selected;
    if (clip == null) return;
    if (framing == _Framing.ball) {
      setState(() => _framing = _Framing.ball);
      await _decide('ball');
      return;
    }
    final plan = _plans[_id(clip)];
    final x = plan?['subject_x'];
    if (x is num && 0 <= x && x <= 1) {
      // Reuse the confirmed pick instead of asking for it again.
      setState(() => _framing = _Framing.shooter);
      await _decide('shooter');
      return;
    }
    setState(() => _notice = '这个片段还没有点选球员，请先点一下球员上半身。');
  }

  void _advance() {
    final clip = _selected;
    if (clip == null) return;
    final index = _clips.indexOf(clip);
    final remaining = [..._clips.skip(index + 1), ..._clips.take(index)];
    final pending = remaining.where((item) => !_ready(item));
    if (pending.isNotEmpty) {
      unawaited(_open(pending.first));
    } else {
      setState(() => _notice = '所有片段都已确认构图。');
    }
  }

  String _label(String? status) => switch (status) {
    'auto' => '自动找到',
    'manual' => '已点选',
    'ball' => '沿用跟球',
    'pending' => '待点选',
    _ => '待处理',
  };

  String _clock(int ms) {
    final seconds = ms ~/ 1000;
    return '${(seconds ~/ 60).toString().padLeft(2, '0')}:${(seconds % 60).toString().padLeft(2, '0')}.${ms % 1000 ~/ 100}';
  }

  @override
  Widget build(BuildContext context) {
    final pending = _clips.where((clip) => !_ready(clip)).length;
    final theme = Theme.of(context);
    return AlertDialog(
      title: Text(context.bheText(_previewTitle)),
      content: SizedBox(
        width: 1000,
        height: 560,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (_preparing)
              Text('正在查找出手人  ${_plans.length} / ${_clips.length}')
            else if (_empty)
              Text('当前筛选没有可导出的片段，请返回调整球员筛选。')
            else
              Text(
                '共 ${_clips.length} 个片段 · '
                '${_plans.values.where((plan) => plan['status'] == 'auto').length} 个自动找到 · '
                '$pending 个待点选',
              ),
            if (_preparing)
              const Padding(
                padding: EdgeInsets.only(top: 12),
                child: LinearProgressIndicator(),
              ),
            if (_error != null)
              Padding(
                padding: const EdgeInsets.only(top: 10),
                child: SelectableText(
                  _error!,
                  key: const Key('portrait-trial-error'),
                  style: TextStyle(color: theme.colorScheme.error),
                ),
              ),
            if (_notice != null)
              Padding(
                padding: const EdgeInsets.only(top: 10),
                child: Text(_notice!, key: const Key('portrait-trial-notice')),
              ),
            const SizedBox(height: 12),
            Expanded(
              child: _empty && !_preparing
                  ? const Center(child: Text('没有可预览的片段'))
                  : Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        SizedBox(
                          width: 218,
                          child: ListView.builder(
                            itemCount: _clips.length,
                            itemBuilder: (context, index) {
                              final clip = _clips[index];
                              final player = clip['player_name'] as String?;
                              return ListTile(
                                key: Key('portrait-trial-clip-${_id(clip)}'),
                                dense: true,
                                selected: _selected?['id'] == clip['id'],
                                title: Text(
                                  '${_clock(_event(clip))}${player == null ? '' : '  $player'}',
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                ),
                                subtitle: Text(_label(_status(clip))),
                                onTap: _preparing || _working
                                    ? null
                                    : () => _open(clip),
                              );
                            },
                          ),
                        ),
                        const SizedBox(width: 16),
                        Expanded(child: _buildInspector()),
                      ],
                    ),
            ),
          ],
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(context, false),
          child: const Text('返回'),
        ),
        if (!_preparing && _needsModel)
          TextButton(
            onPressed: () => _previewOnly
                ? _identify(downloadModel: true)
                : _prepare(downloadModel: true),
            child: Text(context.bheText('下载人物模型（约 3.7 MB）')),
          )
        else if (!_previewOnly && !_preparing && _plans.length < _clips.length)
          TextButton(onPressed: _prepare, child: const Text('重试准备'))
        else if (!_previewOnly && !_preparing && !_empty)
          TextButton(
            onPressed: _working ? null : _prepare,
            child: const Text('重新生成预览'),
          ),
        if (!_previewOnly)
          FilledButton(
            onPressed: _canConfirm && !_working
                ? () {
                    Navigator.pop(context, true);
                  }
                : null,
            child: const Text('确认构图并继续导出'),
          ),
      ],
    );
  }

  Widget _buildInspector() {
    final clip = _selected;
    if (clip == null) {
      return Center(child: Text(_clips.isEmpty ? '暂无可预览的片段' : '选择一个片段查看预览'));
    }
    if (_previewOnly && _frame == null) {
      return Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (_canIdentify)
              const Padding(
                padding: EdgeInsets.only(bottom: 12),
                child: Text('尚无人物构图的片段会先预览跟球效果。'),
              ),
            Wrap(
              spacing: 12,
              children: [
                FilledButton.icon(
                  onPressed: _working ? null : _playPreview,
                  icon: const Icon(Icons.play_arrow),
                  label: const Text('播放集锦预览'),
                ),
                if (_canIdentify)
                  OutlinedButton(
                    onPressed: _working ? null : _identify,
                    child: const Text('识别出手人'),
                  ),
              ],
            ),
          ],
        ),
      );
    }
    final frame = _frame;
    final track = _tracks[_id(clip)];
    final canClick = !_working && frame != null && frame['time_ms'] == _time;
    final low = _start(clip);
    final high = math.max(low + 1, _end(clip) - 1);
    final next = _clips.any((other) => !_ready(other));
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text('播放预览；需要点选时拖到出手那一刻，在左图点球员上半身。'),
        const SizedBox(height: 8),
        Expanded(
          child: frame == null
              ? Center(
                  child: _working
                      ? const CircularProgressIndicator()
                      : const Text('暂无预览'),
                )
              : LayoutBuilder(
                  builder: (context, constraints) => Row(
                    children: [
                      Expanded(
                        flex: 4,
                        child: Center(
                          child: ConstrainedBox(
                            constraints: BoxConstraints(
                              maxHeight: constraints.maxHeight,
                            ),
                            child: AspectRatio(
                              aspectRatio: (frame['aspect'] as num).toDouble(),
                              child: _CropPreview(
                                frame: frame,
                                track: track,
                                time: _time,
                                cropped: false,
                                onSelect: canClick
                                    ? (point) => _decide('manual', point, _time)
                                    : null,
                              ),
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Center(
                          child: ConstrainedBox(
                            constraints: BoxConstraints(
                              maxHeight: constraints.maxHeight,
                            ),
                            child: AspectRatio(
                              aspectRatio: 9 / 16,
                              child: _CropPreview(
                                frame: frame,
                                track: track,
                                time: _time,
                                cropped: true,
                              ),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
        ),
        Slider(
          value: _time.clamp(low, high).toDouble(),
          min: low.toDouble(),
          max: high.toDouble(),
          onChanged: _working
              ? null
              : (value) {
                  setState(() {
                    _time = value.round();
                  });
                },
          onChangeEnd: _working ? null : (value) => _seek(value.round()),
        ),
        Wrap(
          spacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            IconButton(
              key: const Key('portrait-trial-play'),
              tooltip: widget.previewFraming == 'original' ? '播放横屏预览' : '播放竖屏预览',
              onPressed: _working || frame == null ? null : _playPreview,
              icon: const Icon(Icons.play_arrow),
            ),
            Text('${_clock(_time)}  ·  ${_label(_status(clip))}'),
            SegmentedButton<_Framing>(
              key: const Key('portrait-trial-framing'),
              segments: const [
                ButtonSegment(value: _Framing.shooter, label: Text('人物居中')),
                ButtonSegment(value: _Framing.ball, label: Text('跟球')),
              ],
              selected: {_framing},
              onSelectionChanged: _working
                  ? null
                  : (value) => _setFraming(value.first),
            ),
            TextButton(
              onPressed: _working ? null : () => _decide('ball'),
              child: const Text('这一球沿用跟球'),
            ),
            TextButton(
              onPressed: _working || !next ? null : _advance,
              child: const Text('下一条待点选'),
            ),
          ],
        ),
      ],
    );
  }
}

/// Draws the source frame and the 9:16 crop window saved for this clip.
class _CropPreview extends StatelessWidget {
  const _CropPreview({
    required this.frame,
    required this.cropped,
    required this.time,
    this.track,
    this.onSelect,
  });

  final JsonMap frame;
  final JsonMap? track;
  final int time;
  final bool cropped;
  final void Function(Offset)? onSelect;

  /// Crop centre at [time], read from the same saved path export renders.
  double get _center {
    final path = track;
    if (path == null) {
      return (frame['left'] as num).toDouble() +
          (frame['width'] as num).toDouble() / 2;
    }
    final centers = (path['centers'] as List).cast<num>();
    final start = path['start_ms'] as int;
    // The engine samples the saved path at 10 Hz (SAMPLE_FPS).
    final sample = (time - start) * 10 / 1000;
    final index = sample.clamp(0, centers.length - 1).floor();
    final next = math.min(index + 1, centers.length - 1);
    final ratio = sample - index;
    return (centers[index] + (centers[next] - centers[index]) * ratio) /
        (path['width'] as num);
  }

  @override
  Widget build(BuildContext context) => LayoutBuilder(
    builder: (context, bounds) {
      final w = bounds.maxWidth;
      final h = bounds.maxHeight;
      final left = math.min(
        1 - (frame['width'] as num).toDouble(),
        math.max(0, _center - (frame['width'] as num).toDouble() / 2),
      );
      final top = (frame['top'] as num).toDouble();
      final width = (frame['width'] as num).toDouble();
      final height = (frame['height'] as num).toDouble();
      final picture = Image.file(
        File(frame['path'] as String),
        fit: BoxFit.fill,
        gaplessPlayback: true,
        errorBuilder: (_, _, _) => const Center(child: Text('画面加载失败')),
      );
      if (cropped) {
        return Stack(
          clipBehavior: Clip.hardEdge,
          children: [
            Positioned(
              left: -left * w / width,
              top: -top * h / height,
              width: w / width,
              height: h / height,
              child: picture,
            ),
          ],
        );
      }
      return MouseRegion(
        cursor: onSelect == null
            ? MouseCursor.defer
            : SystemMouseCursors.precise,
        child: GestureDetector(
          onTapDown: onSelect == null
              ? null
              : (details) {
                  onSelect!(
                    Offset(
                      (details.localPosition.dx / w).clamp(0, 1),
                      (details.localPosition.dy / h).clamp(0, 1),
                    ),
                  );
                },
          child: Stack(
            fit: StackFit.expand,
            children: [
              picture,
              Positioned(
                left: left * w,
                top: top * h,
                width: width * w,
                height: height * h,
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    border: Border.all(
                      color: Theme.of(context).colorScheme.primary,
                      width: 2,
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      );
    },
  );
}

class _PortraitPlayback extends StatefulWidget {
  const _PortraitPlayback({
    required this.path,
    required this.index,
    required this.count,
    required this.aspectRatio,
    required this.load,
  });

  final String path;
  final int index;
  final int count;
  final double aspectRatio;
  final Future<String> Function(int) load;

  @override
  State<_PortraitPlayback> createState() => _PortraitPlaybackState();
}

class _PortraitPlaybackState extends State<_PortraitPlayback> {
  late final Player _player;
  late final VideoController _controller;
  String? _error;
  bool _loading = true;
  late int _index;
  late final StreamSubscription<bool> _completed;

  @override
  void initState() {
    super.initState();
    _index = widget.index;
    _player = Player();
    _controller = VideoController(_player);
    _completed = _player.stream.completed.listen((done) {
      if (done && !_loading && _index + 1 < widget.count) {
        unawaited(_open(_index + 1));
      }
    });
    unawaited(_open(_index, path: widget.path));
  }

  Future<void> _open(int index, {String? path}) async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      await _player.pause();
      final mediaPath = path ?? await widget.load(index);
      if (!mounted) return;
      await _player.open(Media(mediaPath));
      if (mounted) setState(() => _index = index);
    } catch (error) {
      if (mounted) setState(() => _error = '无法播放预览：$error');
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  void dispose() {
    unawaited(_completed.cancel());
    unawaited(_player.dispose());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AlertDialog(
    title: Text('${widget.aspectRatio > 1 ? '横屏' : '竖屏'}预览 ${_index + 1} / ${widget.count}'),
    content: SizedBox(
      width: widget.aspectRatio > 1 ? 700 : 320,
      child: AspectRatio(
        aspectRatio: widget.aspectRatio,
        child: _loading
            ? const Center(child: CircularProgressIndicator())
            : _error == null
            ? Video(controller: _controller)
            : Center(child: Text(_error!)),
      ),
    ),
    actions: [
      TextButton(
        onPressed: !_loading && _index > 0 ? () => _open(_index - 1) : null,
        child: const Text('上一球'),
      ),
      TextButton(
        onPressed: !_loading && _index + 1 < widget.count
            ? () => _open(_index + 1)
            : null,
        child: const Text('下一球'),
      ),
      TextButton(
        onPressed: () => Navigator.pop(context),
        child: const Text('返回构图'),
      ),
    ],
  );
}
