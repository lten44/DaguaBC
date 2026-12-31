import 'dart:convert';
import 'dart:io';

import 'package:shared_preferences_platform_interface/shared_preferences_platform_interface.dart';

typedef InheritedProject = ({
  String path,
  String name,
  int duration,
  bool available,
});

/// A separate process of this same executable runs the project editor.
class InheritedWorkspace {
  const InheritedWorkspace(this.root, this.runtime, [this.folders = const []]);
  final String root;
  final String runtime;
  final List<String> folders;
  static String? _initialProject;
  static String? takeInitialProject() {
    final project = _initialProject;
    _initialProject = null;
    return project;
  }

  static InheritedWorkspace? current;
  static const argument = '--inherited-projects';

  static Future<InheritedWorkspace> locate() async =>
      await _find() ?? (throw const FormatException('未找到已继承的工程目录，请先完成旧版工程迁移。'));

  static Future<InheritedWorkspace?> _find() async {
    var parent = File(Platform.resolvedExecutable).parent;
    for (var i = 0; i < 10; i++) {
      if (await File('${parent.path}/scripts/auto_game.py').exists()) break;
      parent = parent.parent;
    }
    final base = '${parent.path}/.tooling/auto-game';
    final config = File('$base/inherited-projects.txt');
    if (!Platform.environment.containsKey('DAGUABC_INHERITED_ROOT') &&
        !await config.exists()) {
      return null;
    }
    final runtime = '$base/runtime';
    for (final file in [
      'python/python.exe',
      'engine/python/basketball_engine/__main__.py',
    ]) {
      if (!await File('$runtime/$file').exists()) {
        throw FormatException('1.0 本机运行包不完整，缺少 $file。');
      }
    }
    final path =
        Platform.environment['DAGUABC_INHERITED_ROOT'] ??
        (await config.exists() ? await config.readAsString() : '');
    final folder = Directory(path.trim());
    if (path.trim().isEmpty || !folder.isAbsolute || !await folder.exists()) {
      throw const FormatException('未找到已继承的工程目录，请先完成旧版工程迁移。');
    }
    final root = await folder.resolveSymbolicLinks();
    final marker = File('$root/.daguabc-inherited-v1');
    if (!await marker.exists()) {
      throw const FormatException('未找到继承记录，无法将原工程当作工作副本打开。');
    }
    final manifest = jsonDecode(await marker.readAsString());
    if (manifest is! Map ||
        manifest['version'] != 1 ||
        manifest['projects'] is! List) {
      throw const FormatException('工程继承记录不完整，请核对迁移结果。');
    }
    final folders = (manifest['projects'] as List).cast<String>().toSet();
    if (folders.any(
      (p) =>
          p.isEmpty || p == '.' || p == '..' || p.contains(RegExp(r'[\\/:]')),
    )) {
      throw const FormatException('继承目录记录异常，未打开工程。');
    }
    return InheritedWorkspace(root, runtime, folders.toList());
  }

  bool allowsShortcut(String path) =>
      folders.any((f) => '$root${Platform.pathSeparator}$f' == path) &&
      permits('open_project', {'project_root': path});

  static Future<List<InheritedProject>> recent() async =>
      await (await _find())?.readProjects() ?? [];

  Future<List<InheritedProject>> readProjects() async {
    // Query only the migrated databases, never the original project library.
    // A missing or locked project must not hide the rest of the matches.
    const query = r'''
import json, pathlib, sqlite3, sys
result = []
for path in sys.argv[1:]:
    try:
        uri = (pathlib.Path(path) / 'project.db').as_uri() + '?mode=ro'
        db = sqlite3.connect(uri, uri=True, timeout=0.5)
        try:
            row = db.execute('SELECT name, updated_at, (SELECT SUM(duration_ms) FROM videos) FROM projects LIMIT 1').fetchone()
            if row:
                result.append([path, *row])
        finally:
            db.close()
    except sqlite3.Error:
        continue
print(json.dumps(sorted(result, key=lambda r: r[2] or '', reverse=True)))
''';
    final paths = folders
        .map((f) => '$root${Platform.pathSeparator}$f')
        .toSet();
    final valid = paths.where(allowsShortcut).toList();
    final projects = <InheritedProject>[];
    if (valid.isNotEmpty) {
      final proc = await Process.run(
        '$runtime/python/python.exe',
        ['-I', '-B', '-X', 'utf8', '-c', query, ...valid],
        workingDirectory: runtime,
        stdoutEncoding: utf8,
        stderrEncoding: utf8,
      );
      if (proc.exitCode != 0) {
        throw FileSystemException('无法读取旧版工程：${proc.stderr}');
      }
      for (final row
          in (jsonDecode(proc.stdout as String) as List).cast<List>()) {
        final path = row[0] as String;
        if (paths.remove(path)) {
          projects.add((
            path: path,
            name: row[1] as String,
            duration: row[3] as int? ?? 0,
            available: true,
          ));
        }
      }
    }
    for (final path in paths) {
      projects.add((
        path: path,
        name: path.split(Platform.pathSeparator).last,
        duration: 0,
        available: false,
      ));
    }
    return projects;
  }

  static Future<void> launch([String? project]) async {
    final workspace = await locate();
    if (project != null && !workspace.allowsShortcut(project)) {
      throw const FormatException('继承工程已移动或不可用，请刷新列表。');
    }
    await Process.start(
      Platform.resolvedExecutable,
      [argument],
      environment: {
        'DAGUABC_INHERITED_ROOT': workspace.root,
        'DAGUABC_INHERITED_PROJECT': project ?? '',
      },
      workingDirectory: File(Platform.resolvedExecutable).parent.path,
      mode: ProcessStartMode.detached,
    );
  }

  Future<void> activate() async {
    final target = Platform.environment['DAGUABC_INHERITED_PROJECT'];
    if (target != null && target.isNotEmpty) {
      if (!allowsShortcut(target)) {
        throw const FormatException('所选工程不在继承记录中或不可用。');
      }
      _initialProject = target;
    }
    final prefs = File('$root/.daguabc-editor-preferences.json');
    final initial = <String, Object>{};
    if (await prefs.exists()) {
      initial.addAll(
        (jsonDecode(await prefs.readAsString()) as Map).cast<String, Object>(),
      );
    } else {
      // Do not import the old editor's recent roots or output locations.
      final previous = await SharedPreferencesStorePlatform.instance.getAll();
      for (final key in [
        'flutter.bhe.player_groups',
        'flutter.bhe.default_player_group',
      ]) {
        if (previous.containsKey(key)) initial[key] = previous[key]!;
      }
    }
    SharedPreferencesStorePlatform.instance = _EditorPreferences(
      prefs,
      initial,
    );
    current = this;
  }

  /// Cover manual selection, automatic reopening and cache operations.
  bool permits(String command, Map<String, dynamic> payload) {
    if (command == 'list_recent_projects') {
      return (payload['roots'] as List).every(
        (p) => p == root || permits('open_project', {'project_root': p}),
      );
    }
    final path = payload['project_root'] ?? payload['root_path'];
    if (path == null) return true;
    final directory = Directory(path as String).absolute;
    if (directory.parent.path.toLowerCase() != root.toLowerCase()) return false;
    if (command == 'create_project') {
      return FileSystemEntity.typeSync(directory.path, followLinks: false) ==
          FileSystemEntityType.notFound;
    }
    if (const {
      'open_project',
      'delete_project',
      'cleanup_artifacts',
    }.contains(command)) {
      final db = File('${directory.path}/project.db');
      if (!directory.existsSync() || !db.existsSync()) return false;
      if (directory.resolveSymbolicLinksSync().toLowerCase() !=
          directory.path.toLowerCase()) {
        return false;
      }
      return db.resolveSymbolicLinksSync().toLowerCase() ==
          '${directory.path}${Platform.pathSeparator}project.db'.toLowerCase();
    }
    return true;
  }

  static String restoreHint(String path) =>
      '请将同一份原片恢复到下方路径，再重新打开工程。不要用压缩版替代。\n$path';

  /// Use the read-only project summary before open_project, which can
  /// otherwise change calibration automatically for a rotated replacement.
  // Dart FileStat on Windows drops fractional seconds. Read the original
  // nanosecond timestamp with the same Python runtime that indexed the file.
  Future<String?> changedSource(List<dynamic> videos) async {
    const check = r'''
import json, os, stat, sys
for item in json.load(sys.stdin):
    try:
        info = os.stat(item['source_path'])
    except FileNotFoundError:
        continue
    if (not stat.S_ISREG(info.st_mode) or info.st_size != item['source_size_bytes']
            or info.st_mtime_ns != item['source_mtime_ns']):
        print(json.dumps(item['source_path']))
        break
else:
    print('null')
''';
    final p = await Process.start('$runtime/python/python.exe', [
      '-I',
      '-B',
      '-X',
      'utf8',
      '-c',
      check,
    ], workingDirectory: runtime);
    final output = p.stdout.transform(utf8.decoder).join();
    final errors = p.stderr.transform(utf8.decoder).join();
    p.stdin.add(utf8.encode(jsonEncode(videos)));
    await p.stdin.close();
    if (await p.exitCode != 0) {
      throw FileSystemException('无法核对原片信息：${await errors}');
    }
    return jsonDecode(await output) as String?;
  }
}

/// Prefixes still rewrite the original preferences file on Windows.
class _EditorPreferences extends SharedPreferencesStorePlatform {
  _EditorPreferences(this.file, this.values);
  final File file;
  final Map<String, Object> values;
  Future<void> _pending = Future.value();

  Future<bool> _write(void Function(Map<String, Object>) change) async {
    final result = _pending.then((_) async {
      final next = Map<String, Object>.from(values);
      change(next);
      final temp = File('${file.path}.$pid.tmp');
      await temp.writeAsString(jsonEncode(next), flush: true);
      await temp.rename(file.path);
      values
        ..clear()
        ..addAll(next);
    });
    // Keep the queue available. The original failure goes to the caller.
    _pending = result.catchError((Object _) {});
    await result;
    return true;
  }

  @override
  Future<Map<String, Object>> getAll() async => Map.of(values);
  @override
  Future<bool> setValue(String valueType, String key, Object value) =>
      _write((next) => next[key] = value);
  @override
  Future<bool> remove(String key) => _write((next) => next.remove(key));
  @override
  Future<bool> clear() => _write((next) => next.clear());
}
