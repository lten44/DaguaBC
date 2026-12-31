import 'dart:async';
import 'dart:convert';
import 'dart:io';

typedef Json = Map<String, Object?>;
typedef Progress = void Function(String stage, double fraction);
typedef PreviewSink = void Function(Json batch);

enum FrameQueue { outcome, shooter, challenge }

FrameQueue? frameQueueFromEnvironment(String? name) => switch (name) {
  null || '' => null,
  '1' => FrameQueue.outcome,
  'shooter' => FrameQueue.shooter,
  'challenge' => FrameQueue.challenge,
  _ => throw const LocalFailure('未知标注入口，未打开本机记录。'),
};

Json objectOf(Object? v) {
  if (v is! Map<String, Object?>) throw const FormatException('无法读取本机记录');
  return v;
}

extension RecordFields on Json {
  String str(String k) => this[k] as String? ?? '';
  int integer(String k) => this[k] as int? ?? 0;
  double number(String k) => (this[k] as num?)?.toDouble() ?? 0;
  bool yes(String k) => this[k] == true;
  Json sub(String k) => objectOf(this[k]);
  List<Json> rows(String k) =>
      (this[k] as List<Object?>? ?? const []).map(objectOf).toList();
  List<double> numbers(String k) => (this[k] as List<Object?>? ?? const [])
      .map((n) => (n as num).toDouble())
      .toList();
  Json get identity => {
    'session': str('session'),
    'revision': integer('revision'),
  };
}

class LocalFailure implements Exception {
  final String message;
  const LocalFailure(this.message);
  @override
  String toString() => message;
}

abstract interface class GameBridge {
  Future<Json> call(
    String command,
    Json fields, {
    Progress? progress,
    PreviewSink? onPreview,
  });
  void cancel();
  void close();
}

abstract interface class PracticeDraftSource {
  Future<Json?> readPracticeDraft();
}

class LocalGameBridge implements GameBridge, PracticeDraftSource {
  LocalGameBridge({this.workspace, this.testRecords, this.frameQueue});

  @override
  Future<Json?> readPracticeDraft() async {
    if (testRecords == null &&
        Platform.environment['DAGUABC_NET_REVIEW'] != '1') {
      return null;
    }
    final file = File(
      '${_root().path}/.tooling/auto-game/sessions/net-review/practice-draft.json',
    );
    if (!await file.exists()) return null;
    if (await file.length() > 1024 * 1024) {
      throw const FormatException('练习草稿过大');
    }
    return objectOf(jsonDecode(await file.readAsString()));
  }

  final Directory? workspace;
  final String? testRecords;
  final FrameQueue? frameQueue;
  Process? _process;
  int _serial = 0;
  Completer<Json>? _pending;
  Progress? _progress;
  PreviewSink? _preview;
  bool _closed = false;

  Directory _root() {
    if (workspace != null) return workspace!.absolute;
    var folder = File(Platform.resolvedExecutable).parent;
    for (var i = 0; i < 10; i++) {
      if (File('${folder.path}/scripts/auto_game.py').existsSync() &&
          File('${folder.path}/apps/desktop/pubspec.yaml').existsSync()) {
        return folder;
      }
      folder = folder.parent;
    }
    throw const LocalFailure('请从 DaguaBC 隔离开发目录打开。');
  }

  Future<Process> _start() async {
    final root = _root();
    final runtime = '${root.path}/.tooling/auto-game/runtime';
    final python = File('$runtime/python/python.exe');
    final script = File('${root.path}/scripts/auto_game.py');
    if (!await python.exists() || !await script.exists()) {
      throw const LocalFailure('缺少 1.0 本机运行包或分析脚本，请检查 .tooling/auto-game/runtime 和 scripts。');
    }
    final temp = Directory('${root.path}/.tooling/auto-game/temp');
    await temp.create(recursive: true);
    final p = await Process.start(
      python.path,
      [
        '-I',
        '-B',
        '-u',
        '-X',
        'utf8',
        script.path,
        '--server',
        if (frameQueue == FrameQueue.shooter) '--shooter-review',
        if (frameQueue == FrameQueue.challenge) '--challenge-review',
        if (testRecords != null) ...['--test-records', testRecords!],
      ],
      workingDirectory: root.path,
      environment: {'TEMP': temp.path, 'TMP': temp.path},
    );
    if (_closed) {
      await p.stdin.close();
      throw const LocalFailure('窗口已关闭。');
    }
    _process = p;
    p.stdout
        .transform(utf8.decoder)
        .transform(const LineSplitter())
        .listen(
          _receive,
          onError: (Object error) => _fail('本机分析返回了无法解读的数据。'),
          onDone: () {
            if (_process == p) {
              _process = null;
              _fail('分析进程已退出，保存过的记录仍可重开。');
            }
          },
        );
    unawaited(p.stderr.drain<void>());
    return p;
  }

  void _fail(String reason) {
    final c = _pending;
    if (c != null && !c.isCompleted) c.completeError(LocalFailure(reason));
  }

  void _receive(String line) {
    try {
      final msg = objectOf(jsonDecode(line));
      final c = _pending;
      if (c == null || c.isCompleted || msg['id'] != _serial) return;
      if (msg.containsKey('error')) {
        _fail(msg.str('error'));
      } else if (msg.containsKey('preview')) {
        try {
          _preview?.call(msg.sub('preview'));
        } on Object {
          // A corrupt optional batch is not a terminal worker response. Hold
          // the request slot until cancellation or the actual result arrives.
          cancel();
          _progress?.call('invalidPreview', 0);
        }
      } else if (msg.containsKey('stage')) {
        _progress?.call(msg.str('stage'), msg.number('progress'));
      } else {
        c.complete(msg.sub('result'));
      }
    } on Object {
      _fail('本机分析返回了无法解读的数据。');
    }
  }

  @override
  Future<Json> call(
    String command,
    Json fields, {
    Progress? progress,
    PreviewSink? onPreview,
  }) async {
    if (_closed || _pending != null) throw const LocalFailure('请等待当前操作完成。');
    final c = Completer<Json>();
    _pending = c;
    _progress = progress;
    _preview = command == 'analyze' ? onPreview : null;
    _serial++;
    try {
      final p = _process ?? await _start();
      p.stdin.writeln(
        jsonEncode({...fields, 'command': command, 'id': _serial}),
      );
      return await c.future;
    } on LocalFailure {
      rethrow;
    } on Object {
      throw const LocalFailure('本机分析进程未能连接，请重新打开。');
    } finally {
      _pending = null;
      _progress = null;
      _preview = null;
    }
  }

  @override
  void cancel() {
    _preview = null;
    if (_pending != null) {
      _process?.stdin.writeln(jsonEncode({'command': 'cancel', 'id': _serial}));
    }
  }

  @override
  void close() {
    _closed = true;
    cancel();
    final p = _process;
    _process = null;
    if (p != null) unawaited(p.stdin.close());
    _fail('窗口已关闭。');
  }
}
