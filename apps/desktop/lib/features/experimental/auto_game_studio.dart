import 'dart:async';
import 'dart:convert';
import 'dart:io' show Directory, Platform, Process, ProcessException, ProcessStartMode;
import 'dart:math' as math;
import 'dart:ui' show AppExitResponse;
import 'dart:ui' as ui show Image, FrameInfo, instantiateImageCodec;

import 'package:desktop_drop/desktop_drop.dart';
import 'package:desktop/core/inherited_workspace.dart';
import 'package:file_selector/file_selector.dart';
import 'package:flutter/foundation.dart' show mapEquals;
import 'package:flutter/gestures.dart' show kPrimaryButton;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../review/review_shortcuts.dart' show keyCapLabel, reviewPlayerKeys;
import 'auto_game_bridge.dart';
import 'auto_game_media.dart';

part 'auto_game_controls.dart';
part 'auto_game_models.dart';
part 'auto_game_review.dart';
part 'auto_game_dialogs.dart';
part 'auto_game_compare.dart';
part 'auto_game_contact_sheet.dart';
part 'auto_game_notes.dart';
part 'auto_game_practice.dart';
part 'auto_game_reel.dart';

const _ink = Color(0xff0d131b);
const _panel = Color(0xff171f2b);
const _line = Color(0xff303b4c);
const _text = Color(0xfff1f5fa);
const _sub = Color(0xffa3b2c6);
const _orange = Color(0xffff995f);
const _green = Color(0xff73e4bc);
const _blue = Color(0xff88c3ff);
const _small = TextStyle(fontSize: 12.5, color: _sub, height: 1.5);
const _heading = TextStyle(
  fontSize: 18,
  fontWeight: FontWeight.w700,
  color: _text,
);
const _gap = SizedBox(width: 10, height: 10);
const _pad = EdgeInsets.all(18);
const _radius = BorderRadius.all(Radius.circular(16));

const _phases = {
  'unknown': '未分阶段',
  'match': '比赛',
  'warmup': '热身',
  'between_games': '换队',
  'pause': '暂停',
  'unrelated': '无关画面',
};
const _progressLabels = {
  'load': '加载本机识别模型',
  'fingerprint': '核对原始录像',
  'scan': '寻找篮筐和球路',
  'verify': '逐帧复核过筐轨迹',
  'players': '定位持球和离手瞬间',
  'grouping': '核对跨片段的球员身份',
  'saving': '保存识别证据',
  'waitingToSave': '分析已完成，等待写入记录',
  'export': '生成个人集锦',
};

String _devices(Json model) {
  String label(String key) => switch (model[key]) {
    'DmlExecutionProvider' => 'DirectML',
    'CPUExecutionProvider' => 'CPU',
    _ => '未启用',
  };
  final providers = {
    model['provider'],
    if (model['fixed_providers'] is Map) ...model.sub('fixed_providers').values,
  };
  final ball = providers.length > 1 ? 'DirectML + CPU' : label('provider');
  final person = label('person_provider');
  final fellBack = model['fallback'] is Map && model.sub('fallback').isNotEmpty;
  final decode = model['decode'] is Map ? model.sub('decode') : null;
  final reader = decode == null
      ? ''
      : decode['fallback'] != null
      ? ' · 全幅解码已回退'
      : decode.integer('cudaFrames') > 0
      ? ' · 全幅硬解'
      : '';
  return '球 $ball · 人 $person${fellBack ? '（已回退）' : ''}$reader';
}

class AutoGameStudio extends StatelessWidget {
  const AutoGameStudio({
    super.key,
    required this.bridge,
    this.pickVideo,
    this.pickFolder,
    this.frameQueue,
  });
  final GameBridge bridge;
  final FrameQueue? frameQueue;
  final Future<String?> Function()? pickVideo, pickFolder;
  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'DaguaBC · 自动剪辑',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      colorScheme: ColorScheme.fromSeed(
        seedColor: _orange,
        brightness: Brightness.dark,
        primary: _orange,
        onPrimary: _ink,
        surface: _panel,
        onSurface: _text,
        outline: _line,
      ),
      scaffoldBackgroundColor: _ink,
      fontFamily: 'Microsoft YaHei UI',
      dividerColor: _line,
      dividerTheme: const DividerThemeData(color: _line, space: 1),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: _ink,
        isDense: true,
        contentPadding: const EdgeInsets.symmetric(
          horizontal: 13,
          vertical: 15,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: _line),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: _line),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          minimumSize: const Size(0, 42),
          textStyle: const TextStyle(
            fontFamily: 'Microsoft YaHei UI',
            fontWeight: FontWeight.w700,
            fontSize: 14,
          ),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: _text,
          minimumSize: const Size(0, 40),
          side: const BorderSide(color: _line),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
          ),
        ),
      ),
      iconButtonTheme: IconButtonThemeData(
        style: IconButton.styleFrom(foregroundColor: _sub),
      ),
    ),
    home: frameQueue != null
        ? _FrameNotes(bridge: bridge, queue: frameQueue!)
        : _Studio(bridge: bridge, pickVideo: pickVideo, pickFolder: pickFolder),
  );
}

// AbsorbPointer alone allows Tab/Enter to change the selection during IPC.
class _PauseInput extends StatelessWidget {
  const _PauseInput({required this.absorbing, required this.child});
  final bool absorbing;
  final Widget child;

  @override
  Widget build(BuildContext context) => ExcludeFocus(
    excluding: absorbing,
    child: AbsorbPointer(absorbing: absorbing, child: child),
  );
}

class _Studio extends StatefulWidget {
  const _Studio({required this.bridge, this.pickVideo, this.pickFolder});
  final GameBridge bridge;
  final Future<String?> Function()? pickVideo, pickFolder;
  @override
  State<_Studio> createState() => _State();
}

class _State extends State<_Studio> {
  late final AppLifecycleListener lifecycle;
  Json? unsaved;
  bool pickingPractice = false;
  bool pickingPhases = false;
  _LiveReel? reel;
  BasketPlaylist? baskets, checks;
  final begin = TextEditingController(text: '00:00');
  final end = TextEditingController();
  final name = TextEditingController();
  List<Json> recent = [];
  Future<List<InheritedProject>>? inheritedProjects;
  Json? input, review, hint;
  final pickedHoops = <int>{};
  String? selected, selectedHoop;
  String device = 'dml',
      tab = '候选',
      filter = '重点',
      stage = '',
      problem = '',
      label = '';
  double progress = 0, rimWidth = .026;
  bool busy = false,
      cancelling = false,
      personModel = true,
      correcting = false,
      aiming = false,
      dragging = false;
  Uint8List? image;
  int? showing, showingMs, continueAt;
  ({int? pts, int? ms})? retryFrame;
  bool checkLastSelection = false;
  final nameDrafts = <String, ({String original, String draft})>{};
  bool get canClassify =>
      !busy &&
      image != null &&
      current != null &&
      current!.str('evidenceFor').isEmpty &&
      (tab != '候选' || filtered.contains(current));
  GameBridge get engine => widget.bridge;
  Json get game => review!;
  List<Json> get events => review?.rows('events') ?? [];
  List<Json> get hoops => review?.rows('hoops') ?? [];
  Json? get current => events.where((e) => e.str('id') == selected).firstOrNull;
  Json? get hoop => hoops.where((h) => h.str('id') == selectedHoop).firstOrNull;
  Json? get shot =>
      current?['release'] == null ? null : current!.sub('release');
  int get duration => input?.integer('duration') ?? 0;
  bool get home => review == null && input == null;
  bool get cancellable => [
    'scan',
    'verify',
    'players',
    'grouping',
    'fingerprint',
    'waitingToSave',
  ].contains(stage);
  void refresh(VoidCallback f) {
    if (mounted) setState(f);
  }

  @override
  void initState() {
    super.initState();
    lifecycle = AppLifecycleListener(onExitRequested: onExit);
    HardwareKeyboard.instance.addHandler(_playerKey);
    unawaited(history());
  }

  @override
  void dispose() {
    HardwareKeyboard.instance.removeHandler(_playerKey);
    lifecycle.dispose();
    begin.dispose();
    end.dispose();
    name.dispose();
    engine.close();
    super.dispose();
  }

  void say(String value) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..clearSnackBars()
      ..showSnackBar(SnackBar(content: Text(value)));
  }

  Future<void> run(String message, Future<void> Function() fn) async {
    if (busy || !mounted) return;
    setState(() {
      busy = true;
      cancelling = false;
      label = message;
      problem = '';
      stage = '';
      progress = 0;
    });
    try {
      await fn();
    } on FormatException catch (e) {
      refresh(() => problem = e.message);
    } on LocalFailure catch (e) {
      refresh(() => problem = e.message);
    } on Object catch (e) {
      refresh(() => problem = '操作没有完成，请检查录像或目标文件夹（${e.runtimeType}）。');
    } finally {
      refresh(() {
        reel = null;
        busy = false;
        cancelling = false;
        stage = '';
      });
    }
  }

  Future<Json> ask(String c, [Json fields = const {}, PreviewSink? preview]) =>
      engine.call(
        c,
        fields,
        onPreview: preview,
        progress: (s, f) => refresh(() {
          if (s == 'invalidPreview') {
            reel = null;
            cancelling = true;
            problem = '初剪数据不一致，已请求停止分析。';
          }
          stage = s;
          progress = f;
        }),
      );
  Future<void> history() => run('读取本机记录', () async {
    final r = await ask('list');
    refresh(() {
      recent = r.rows('recent');
      inheritedProjects =
          Platform.isWindows &&
              !Platform.environment.containsKey('FLUTTER_TEST')
          ? InheritedWorkspace.recent()
          : null;
      personModel = r.yes('personAvailable');
      input = review = null;
      baskets = null;
      checks = null;
      selected = selectedHoop = null;
      image = null;
    });
  });

  Future<void> choose() async {
    if (busy || unsaved != null) return;
    final file = widget.pickVideo != null
        ? await widget.pickVideo!()
        : (await openFile(
            acceptedTypeGroups: const [
              XTypeGroup(label: '本机篮球录像', extensions: ['mp4', 'mov', 'm4v']),
            ],
          ))?.path;
    if (file != null && mounted) await inspect(file);
  }

  void picture(Json p) {
    image = base64Decode(p.str('jpeg'));
    showing = p.integer('pts');
    showingMs = p.integer('ms');
  }

  Future<void> inspect(String path, {bool seek = false, int? at}) =>
      run('读取录像，查找篮筐', () async {
        if (engine is LocalGameBridge && !await ensureModels()) return;
        final start = at ?? (seek ? readTime(begin.text) : 0);
        final record = await ask('inspect', {
          'path': path,
          'start': start,
          'device': device,
        });
        refresh(() {
          input = record;
          review = null;
          baskets = null;
          checks = null;
          hint = null;
          pickedHoops.clear();
          correcting = false;
          selected = selectedHoop = null;
          picture(record.sub('image'));
          begin.text = clipTime(start);
          if (!seek || readTime(end.text) <= start) {
            end.text = clipTime(duration);
          }
          rimWidth = .026;
        });
      });

  Future<void> analyze() => run('准备分析', () async {
    final a = readTime(begin.text), z = readTime(end.text);
    if (a >= z || a >= duration || z > duration + 1) {
      throw const FormatException('请选择原片范围内的起止时间');
    }
    if ((hint != null || pickedHoops.isNotEmpty) &&
        a != input!.integer('start')) {
      throw const FormatException('起点已变动，请先更新预览，再点选篮筐');
    }
    final preview = _LiveReel(input!.str('path'), a, math.min(z, duration));
    reel = preview;
    final r = await ask(
      'analyze',
      {
        'path': input!.str('path'),
        'firstLook': true,
        'basketPreview': true,
        'start': a,
        'end': z >= duration ? null : z,
        'device': device,
        'hint': hint,
        if (pickedHoops.isNotEmpty)
          'selection': {
            'pts': showing,
            'indexes': pickedHoops.toList()..sort(),
          },
      },
      (batch) {
        if (mounted && !cancelling && reel == preview) {
          refresh(() => preview.receive(batch));
        }
      },
    );
    refresh(() => reel = null);
    await saveResult(r);
  });

  Future<void> saveResult(Json record) async {
    if (!mounted) return;
    if (record.str('unsaved').isNotEmpty) {
      FocusScope.of(context).unfocus();
      refresh(() => unsaved = record);
      return;
    }
    refresh(() => unsaved = null);
    if (record.str('notice').isNotEmpty) {
      refresh(() => problem = record.str('notice'));
      return;
    }
    if (record.str('discarded').isEmpty) await adopt(record);
  }

  Future<bool> confirmDiscard({bool exit = false}) async {
    return await showDialog<bool>(
          context: context,
          builder: (dialog) => AlertDialog(
            title: Text(exit ? '放弃本次分析并退出？' : '放弃未保存的结果？'),
            content: const Text('本次分析还没有写入记录，放弃后需要重新识别。原录像和之前的记录都会保留。'),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(dialog, false),
                child: const Text('保留结果'),
              ),
              TextButton(
                onPressed: () => Navigator.pop(dialog, true),
                child: Text(exit ? '放弃并退出' : '确认放弃'),
              ),
            ],
          ),
        ) ??
        false;
  }

  Future<AppExitResponse> onExit() async {
    if (pickingPractice || pickingPhases) return AppExitResponse.cancel;
    if (busy &&
        (unsaved != null || stage == 'waitingToSave' || stage == 'saving')) {
      return AppExitResponse.cancel;
    }
    if (unsaved == null || !mounted) return AppExitResponse.exit;
    return await confirmDiscard(exit: true)
        ? AppExitResponse.exit
        : AppExitResponse.cancel;
  }

  Future<void> resolveDraft({bool discard = false}) async {
    final token = unsaved?.str('unsaved');
    if (token == null || busy) return;
    if (discard && !await confirmDiscard()) return;
    if (!mounted || unsaved?.str('unsaved') != token) return;
    await run(discard ? '放弃本次结果' : '重试保存', () async {
      final r = await ask(discard ? 'discard_save' : 'retry_save', {
        'unsaved': token,
      });
      await saveResult(r);
    });
  }

  Future<void> openSession(Json item) => run('重新核对原始录像', () async {
    final r = await ask('open', {'session': item.str('session')});
    await adopt(r);
  });

  Future<void> adopt(Json record) async {
    if (!mounted) return;
    final list = BasketPlaylist.fromReview(record);
    final extra = BasketPlaylist.fromReview(record, checks: true);
    setState(() {
      baskets = list;
      checks = extra;
      review = record;
      nameDrafts.clear();
      checkLastSelection = false;
      retryFrame = null;
      input = null;
      image = null;
      tab = '候选';
      selected = selectedHoop = null;
      filter = list != null || extra != null ? '疑似＋查漏' : '重点';
      hint = null;
      pickedHoops.clear();
      if (record.yes('selectionUnresolved')) {
        problem = '预选主框未能稳定匹配。候选都已保留，请在篮筐页重新确认。';
      }
      aiming = false;
      if (events.isEmpty && hoops.isNotEmpty) tab = '篮筐';
      if (filter == '疑似＋查漏' && filtered.isEmpty) filter = '重点';
      if (filtered.isEmpty) filter = '全部';
      final pick =
          filtered.where((e) => e.str('result') == 'likely').firstOrNull ??
          filtered.firstOrNull;
      if (pick != null) select(pick);
      if (pick == null && hoops.isNotEmpty) {
        selectedHoop = hoops.first.str('id');
      }
    });
    await showFrame(
      pts: current?.integer('pts') ?? hoop?.integer('pts'),
      fallback: game.integer('start'),
    );
  }

  void select(Json item) {
    continueAt = null;
    selected = item.str('id');
    selectedHoop = null;
    aiming = false;
    restoreName(item);
  }

  void restoreName(Json item) {
    final saved = item.str('name');
    final entry = nameDrafts[item.str('id')];
    name.text = entry != null && entry.original == saved ? entry.draft : saved;
  }

  void clearFocus() {
    continueAt = null;
    selected = selectedHoop = null;
    retryFrame = null;
    image = null;
    showing = showingMs = null;
    aiming = false;
    name.clear();
  }

  Future<void> showFrame({int? pts, int? fallback}) async {
    refresh(() {
      image = null;
      showing = showingMs = null;
    });
    retryFrame = (pts: pts, ms: fallback);
    final p = await ask('frame', {
      ...game.identity,
      if (pts != null) 'pts': pts else 'ms': fallback,
    });
    if (p.str('jpeg').isEmpty || pts != null && p['pts'] != pts) {
      throw const FormatException('返回的画面与所选时刻不符，请重试。');
    }
    refresh(() {
      picture(p);
      retryFrame = null;
    });
  }

  Future<void> focusEvent(Json item) => run('定位原始画面', () async {
    refresh(() => select(item));
    await showFrame(pts: item.integer('pts'));
  });
  Future<void> focusHoop(Json item) => run('定位篮筐', () async {
    refresh(() {
      selectedHoop = item.str('id');
      selected = null;
      aiming = false;
      name.clear();
    });
    await showFrame(pts: item.integer('pts'));
  });
  Future<void> edit(Json action, {String? note}) =>
      run('保存本次复核', () => applyEdit(action, note: note));

  Future<void> applyEdit(Json action, {String? note}) async {
    final localSelection = const {
      'practice',
      'phase',
      'phases',
    }.contains(action['type']);
    final identity = game.identity;
    final retry = localSelection && checkLastSelection;
    if (localSelection) checkLastSelection = true;
    final updated = await ask('edit', {
      ...identity,
      'action': action,
      if (retry) 'checkSelection': true,
    });
    if (!mounted) return;
    if (localSelection &&
        (updated['session'] != identity['session'] ||
            updated['revision'] != identity.integer('revision') + 1)) {
      throw const FormatException('未能核对保存版本，请重试核对本机记录。');
    }
    final previous = selected;
    final previousMs = current?.integer('ms') ?? 0;
    final previousName = current?.str('name');
    final historyChange = const {'undo', 'redo'}.contains(action['type']);
    final list = BasketPlaylist.fromReview(updated);
    final extra = BasketPlaylist.fromReview(updated, checks: true);
    setState(() {
      baskets = list;
      checks = extra;
      if (previous != null && previousName != null) {
        if (name.text != previousName && (localSelection || historyChange)) {
          nameDrafts[previous] = (original: previousName, draft: name.text);
        } else {
          nameDrafts.remove(previous);
        }
      }
      review = updated;
      checkLastSelection = false;
      aiming = false;
      if (action['type'] == 'manual') {
        final item = events
            .where((e) => e['result'] == 'manual')
            .reduce(
              (a, b) =>
                  (a.integer('ms') - (action['ms'] as int)).abs() <
                      (b.integer('ms') - (action['ms'] as int)).abs()
                  ? a
                  : b,
            );
        select(item);
        filter = '全部';
        tab = '候选';
      }
      if (previous != null && current == null) {
        selected = null;
        if (events.isNotEmpty) select(events.first);
      }
      if (tab == '候选' &&
          (filter == '查漏' || previous != null) &&
          !filtered.contains(current)) {
        final remaining = filtered;
        if (remaining.isNotEmpty && !localSelection && !historyChange) {
          select(
            remaining.where((p) => p.integer('ms') >= previousMs).firstOrNull ??
                remaining.first,
          );
        } else {
          clearFocus();
          if (remaining.isNotEmpty) continueAt = previousMs;
        }
      }
      if (previous != selected || previousName != current?.str('name')) {
        if (current == null) {
          name.clear();
        } else {
          restoreName(current!);
        }
      }
    });
    if (previous != selected && current != null && !localSelection) {
      await showFrame(pts: current!.integer('pts'));
    }
    if (note != null) say(note);
  }

  List<String> get playerKeys =>
      ((game['playerKeys'] as List?)?.cast<String>() ?? names)
          .take(reviewPlayerKeys.length - 1)
          .toList();

  String playerKeyLabel(String player) {
    final index = playerKeys.indexOf(player);
    return index < 0 ? '' : keyCapLabel(reviewPlayerKeys[index + 1].$1);
  }

  bool _canGroup(Json item, Set<String> kept) =>
      item.str('evidenceFor').isEmpty &&
      item.str('practice').isEmpty &&
      item.str('phase') != 'unrelated' &&
      item.str('verdict') != 'skip' &&
      const {'target', 'manual'}.contains(item['scope']) &&
      !(item['conflicts'] as List? ?? const []).any(kept.contains);

  // During a save, bind each subsequent key to the original event and name.
  // Never replay a key against a changed filter, a failed save, or the last
  // clip a second time.
  final _keyAssignments = <({String id, String player})>[];
  Iterator<Json>? _nextKeyTarget;

  bool _playerKey(KeyEvent event) {
    if (event is! KeyDownEvent ||
        event.synthesized ||
        !mounted ||
        review == null ||
        tab != '候选' ||
        (busy && _nextKeyTarget == null) ||
        aiming ||
        unsaved != null ||
        pickingPractice ||
        pickingPhases ||
        ModalRoute.of(context)?.isCurrent != true) {
      return false;
    }
    final keyboard = HardwareKeyboard.instance;
    final focus = FocusManager.instance.primaryFocus?.context;
    if (keyboard.isAltPressed ||
        keyboard.isMetaPressed ||
        keyboard.isControlPressed ||
        keyboard.isShiftPressed ||
        focus?.widget is EditableText ||
        focus?.findAncestorWidgetOfExactType<EditableText>() != null) {
      return false;
    }
    final slot = reviewPlayerKeys.indexWhere(
      (keys) => event.logicalKey == keys.$1 || event.logicalKey == keys.$2,
    );
    if (slot < 0 || slot > playerKeys.length) return false;
    final targets = _nextKeyTarget;
    if (targets != null) {
      if (slot == 0) {
        say('分组保存中，请等画面停稳后再按 0 清除球员。');
      } else if (targets.moveNext()) {
        setState(() {
          _keyAssignments.add((
            id: targets.current.str('id'),
            player: playerKeys[slot - 1],
          ));
        });
      } else {
        say('已到最后一球，后续按键未分组。');
      }
      return true;
    }
    if (!canClassify) return false;
    final item = current!;
    if (name.text != item.str('name')) return false;
    final kept = events
        .where((e) => e['verdict'] == 'keep')
        .map((e) => e.str('id'))
        .toSet();
    if (!_canGroup(item, kept)) return false;
    if (slot == 0) {
      if (item.str('name').isEmpty) return false;
      unawaited(
        edit({
          'type': 'review',
          'event': selected,
          'name': '',
        }, note: '已清除球员，保留进球判断。'),
      );
      return true;
    }
    _nextKeyTarget = filtered
        .skipWhile((e) => e['id'] != selected)
        .skip(1)
        .where((e) => !e.yes('exportable') && _canGroup(e, kept))
        .toList()
        .iterator;
    _keyAssignments.add((id: item.str('id'), player: playerKeys[slot - 1]));
    unawaited(run('保存分组', _saveKeyAssignments));
    return true;
  }

  Future<void> _saveKeyAssignments() async {
    try {
      while (mounted && _keyAssignments.isNotEmpty) {
        final (:id, :player) = _keyAssignments.removeAt(0);
        final kept = events
            .where((e) => e['verdict'] == 'keep')
            .map((e) => e.str('id'))
            .toSet();
        if (selected != id ||
            current == null ||
            image == null ||
            name.text != current!.str('name') ||
            !_canGroup(current!, kept) ||
            !filtered.contains(current)) {
          throw const FormatException('候选已变化，已停止连续分组，请核对当前球。');
        }
        final before = game.identity;
        await applyEdit({
          'type': 'review',
          'event': id,
          'name': player,
          'verdict': 'keep',
        });
        if (!mounted) return;
        if (game['session'] != before['session'] ||
            game['revision'] != before.integer('revision') + 1) {
          throw const FormatException('无法核对保存版本，已停止连续分组。');
        }
        // Some filters already advanced as part of the edit.
        if (selected != id) continue;
        kept.add(id);
        final next = filtered
            .skipWhile((e) => e['id'] != id)
            .skip(1)
            .where((e) => !e.yes('exportable') && _canGroup(e, kept))
            .firstOrNull;
        if (next != null) {
          refresh(() => select(next));
          await showFrame(pts: next.integer('pts'));
        }
      }
    } finally {
      _keyAssignments.clear();
      _nextKeyTarget = null;
    }
  }

  Future<void> classify(String verdict) {
    if (!canClassify) return Future.value();
    FocusScope.of(context).unfocus();
    final e = current!;
    return edit({
      'type': 'review',
      'event': e.str('id'),
      'verdict': verdict,
      if (name.text.trim() != e.str('name')) 'name': name.text.trim(),
    });
  }

  void switchTab(String value) {
    if (busy || unsaved != null) return;
    setState(() => tab = value);
    if (value == '候选') {
      final remaining = filtered;
      if (remaining.isEmpty) {
        setState(clearFocus);
      } else if (!remaining.contains(current)) {
        unawaited(focusEvent(remaining.first));
      }
      return;
    }
    if (value == '篮筐' && hoop == null && hoops.isNotEmpty) {
      final target =
          hoops.where((h) => h['id'] == current?['hoop']).firstOrNull ??
          hoops.first;
      unawaited(focusHoop(target));
    } else if (value != '篮筐' && current == null && events.isNotEmpty) {
      unawaited(focusEvent(filtered.firstOrNull ?? events.first));
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Stack(
        children: [
          _PauseInput(
            absorbing: busy || unsaved != null,
            child: SafeArea(
              child: Column(
                children: [
                  header(),
                  const Divider(),
                  if (problem.isNotEmpty)
                    Container(
                      color: const Color(0xff472a27),
                      padding: const EdgeInsets.symmetric(horizontal: 20),
                      child: Row(
                        children: [
                          const Icon(
                            Icons.info_outline_rounded,
                            color: _orange,
                          ),
                          _gap,
                          Expanded(child: Text(problem)),
                          IconButton(
                            onPressed: () => setState(() => problem = ''),
                            icon: const Icon(Icons.close),
                          ),
                        ],
                      ),
                    ),
                  Expanded(
                    child: Padding(
                      padding: _pad,
                      child: home ? welcome() : workspace(),
                    ),
                  ),
                ],
              ),
            ),
          ),
          if (unsaved != null && !busy) savePending(),
          if (busy && _nextKeyTarget != null && !cancellable)
            Positioned(
              top: 0,
              left: 0,
              right: 0,
              child: LinearProgressIndicator(
                minHeight: 3,
                color: _green,
                semanticsLabel: '正在保存分组，待处理 ${_keyAssignments.length} 球',
              ),
            )
          else if (busy)
            loading(),
        ],
      ),
    );
  }
}
