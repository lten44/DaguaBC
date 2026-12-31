import 'package:flutter/material.dart';

import 'development_event_audit_fixture.dart';
import 'development_event_audit_model.dart';

typedef PickDevelopmentAudit = Future<String?> Function();

typedef LoadPinnedDevelopmentArchive = Future<ArchiveReplayAudit> Function();

enum _AuditStartup { manual, pinnedArchive, rejected }

/// Developer-side display only. No production review callbacks or commands.
class DevelopmentEventAuditApp extends StatelessWidget {
  const DevelopmentEventAuditApp({
    super.key,
    required PickDevelopmentAudit pick,
  }) : _startup = _AuditStartup.manual,
       _pick = pick,
       _load = null;

  const DevelopmentEventAuditApp.pinned({
    super.key,
    required LoadPinnedDevelopmentArchive load,
  }) : _startup = _AuditStartup.pinnedArchive,
       _pick = null,
       _load = load;

  const DevelopmentEventAuditApp.invalidStartup({super.key})
    : _startup = _AuditStartup.rejected,
      _pick = null,
      _load = null;

  final _AuditStartup _startup;
  final PickDevelopmentAudit? _pick;
  final LoadPinnedDevelopmentArchive? _load;

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'DaguaBC · 开发案例审计',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(useMaterial3: true, colorSchemeSeed: Colors.indigo),
    darkTheme: ThemeData(
      useMaterial3: true,
      colorSchemeSeed: Colors.indigo,
      brightness: Brightness.dark,
    ),
    home: switch (_startup) {
      _AuditStartup.manual => _AuditPage(pick: _pick!),
      _AuditStartup.pinnedArchive => _PinnedArchivePage(load: _load!),
      _AuditStartup.rejected => const _StartupScaffold(
        child: Text(
          '启动参数不支持。没有读取任何文件。请退出，从已知入口重新启动。',
          key: ValueKey('development-audit-startup-error'),
        ),
      ),
    },
  );
}

class _StartupScaffold extends StatelessWidget {
  const _StartupScaffold({required this.child});
  final Widget child;

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('开发留档 · 本次只读')),
    body: SafeArea(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(20),
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 880),
            child: SizedBox(width: double.infinity, child: child),
          ),
        ),
      ),
    ),
  );
}

class _PinnedArchivePage extends StatefulWidget {
  const _PinnedArchivePage({required this.load});
  final LoadPinnedDevelopmentArchive load;

  @override
  State<_PinnedArchivePage> createState() => _PinnedArchivePageState();
}

class _PinnedArchivePageState extends State<_PinnedArchivePage> {
  bool _attempted = false;
  bool _loading = false;
  ArchiveReplayAudit? _archive;

  Future<void> _load() async {
    if (_attempted) return;
    setState(() {
      _attempted = true;
      _loading = true;
    });
    try {
      final archive = await widget.load();
      if (!mounted) return;
      if (!archive.fromArchive)
        return; // Pinned route never hosts a synthetic view.
      setState(() => _archive = archive);
    } catch (_) {
      // Never show path, digest, payload or exceptions in a refusal.
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final archive = _archive;
    return _StartupScaffold(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('本次启动只允许核对一个开发留档。不读取原片，不写入或导出。'),
          const SizedBox(height: 12),
          if (!_attempted)
            FilledButton(
              key: const ValueKey('development-audit-pinned-load'),
              onPressed: _load,
              child: const Text('载入本次只读案例'),
            )
          else if (_loading)
            const Text(
              '正在核对留档…',
              key: ValueKey('development-audit-pinned-loading'),
            )
          else if (archive == null)
            const Text(
              '留档未通过核对，没有载入。请退出后从已知入口重试。',
              key: ValueKey('development-audit-pinned-error'),
            )
          else
            _ArchiveBody(archive),
        ],
      ),
    );
  }
}

class _AuditPage extends StatefulWidget {
  const _AuditPage({required this.pick});
  final PickDevelopmentAudit pick;

  @override
  State<_AuditPage> createState() => _AuditPageState();
}

class _AuditPageState extends State<_AuditPage> {
  bool _optedIn = false;
  bool _loading = false;
  bool _invalid = false;
  int _generation = 0;
  EventAuditDocument? _audit;

  void _apply(String text) {
    final parsed = EventAuditDocument.parse(text);
    setState(() {
      _audit = parsed;
      _invalid = false;
    });
  }

  void _loadFixture() {
    if (!_optedIn || _loading) return;
    try {
      _apply(syntheticRapidAuditFixture);
    } on FormatException {
      setState(() {
        _audit = null;
        _invalid = true;
      });
    }
  }

  Future<void> _readChosenJson() async {
    if (!_optedIn || _loading) return;
    final id = ++_generation;
    setState(() {
      _loading = true;
      _invalid = false;
    });
    try {
      final text = await widget.pick();
      if (!mounted || _generation != id || !_optedIn || text == null) return;
      _apply(text);
    } catch (_) {
      if (mounted && _generation == id && _optedIn) {
        setState(() {
          _audit = null;
          _invalid = true;
        });
      }
    } finally {
      if (mounted && _generation == id) {
        setState(() => _loading = false);
      }
    }
  }

  void _reset() {
    setState(() {
      _generation++;
      _optedIn = false;
      _audit = null;
      _loading = _invalid = false;
    });
  }

  @override
  Widget build(BuildContext context) {
    final audit = _audit;
    return Scaffold(
      appBar: AppBar(title: const Text('开发案例审计 · 只读实验')),
      body: SafeArea(
        child: SingleChildScrollView(
          key: const ValueKey('development-audit-scroll'),
          padding: const EdgeInsets.all(20),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 880),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('只打开你选择的开发 JSON。不读比赛视频，不保存选择，不执行导出。'),
                  const SizedBox(height: 12),
                  if (!_optedIn)
                    FilledButton(
                      key: const ValueKey('development-audit-enable'),
                      onPressed: () => setState(() => _optedIn = true),
                      child: const Text('启用只读审计'),
                    )
                  else ...[
                    Wrap(
                      spacing: 8,
                      runSpacing: 6,
                      children: [
                        FilledButton(
                          key: const ValueKey('development-audit-open'),
                          onPressed: _loading ? null : _readChosenJson,
                          child: Text(_loading ? '正在校验…' : '选择本地开发案例 JSON'),
                        ),
                        OutlinedButton(
                          key: const ValueKey('development-audit-fixture'),
                          onPressed: _loading ? null : _loadFixture,
                          child: const Text('查看内置合成事件对照'),
                        ),
                        TextButton(
                          key: const ValueKey('development-audit-reset'),
                          onPressed: _reset,
                          child: const Text('关闭审计'),
                        ),
                      ],
                    ),
                    if (_invalid)
                      Padding(
                        padding: const EdgeInsets.only(top: 14),
                        child: Text(
                          '未加载：文件不可读、版本不支持、超限或证据字段不一致。',
                          key: const ValueKey('development-audit-error'),
                          style: TextStyle(
                            color: Theme.of(context).colorScheme.error,
                          ),
                        ),
                      ),
                    if (audit != null && !_loading) ...[
                      const SizedBox(height: 17),
                      KeyedSubtree(
                        key: ObjectKey(audit),
                        child: switch (audit) {
                          ArchiveReplayAudit value => _ArchiveBody(value),
                          SyntheticEventAudit value => _SyntheticBody(value),
                        },
                      ),
                    ],
                  ],
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _ArchiveBody extends StatelessWidget {
  const _ArchiveBody(this.audit);
  final ArchiveReplayAudit audit;

  @override
  Widget build(BuildContext context) {
    final hist = audit.historical;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          audit.fromArchive ? '既有开发留档 · 非独立准确率测试' : '留档结构样例 · 合成数据',
          key: const ValueKey('development-audit-archive-badge'),
          style: Theme.of(context).textTheme.titleLarge,
        ),
        Text('案例日期 ${audit.projectDate}'),
        const Text('这里只能看历史存档和缓存观测。是否进球、比赛阶段均未知；没有可播放帧或实测自动保留、复核、导出数据。'),
        if (hist == null)
          const Text(
            '历史记录未提供：未知，不是零。',
            key: ValueKey('development-audit-archive-unknown'),
          )
        else
          ExpansionTile(
            title: Text(
              '旧版留档：${hist.matching} 条记录，${hist.visible} 条按旧规则可见'
              '${hist.humanExcluded > 0 ? " · 可见记录中标排除 ${hist.humanExcluded} 条" : ""}',
              key: const ValueKey('development-audit-archive-history'),
            ),
            tilePadding: EdgeInsets.zero,
            children: [
              ListTile(
                dense: true,
                title: Text('历史模型标“进” ${hist.modelMade} 条（不是实际进球）'),
              ),
              ListTile(
                dense: true,
                title: Text('历史人工排除 ${hist.humanExcluded} 条'),
              ),
              ListTile(
                dense: true,
                title: Text('保存过穿越定位 ${hist.storedCrossingAnchors} 条'),
              ),
            ],
          ),
        const SizedBox(height: 8),
        Text(
          '留档观测 ${audit.observations.length} 组；未能关联 ${audit.unboundGroups} 组。',
        ),
        const Text('相同缓存锚点可能对应多条记录；分组不是认定同一球。'),
        for (final (index, value) in audit.observations.indexed)
          Card(
            key: ValueKey('development-audit-observation-$index'),
            margin: const EdgeInsets.only(top: 7),
            child: ListTile(
              title: Text('观测 ${index + 1} · ${_kind(value.kind)}'),
              subtitle: Text(
                '${_basis(value.basis)}\n'
                // V1 receipts carry no exact join from a cache row to a frame.
                // Neither equal cache values nor available footage grant one.
                '${value.cacheMs == null ? "缓存时间未知（未关联到画面）" : "缓存时间 ${value.cacheMs} ms（未关联到画面，不可跳转）"}\n'
                '关联记录 ${value.matchedRows?.toString() ?? "未知"} · '
                '旧界面可见 ${value.visibleRows?.toString() ?? "未知"}'
                '${_notShownSuffix(value)}',
              ),
            ),
          ),
      ],
    );
  }

  static String _notShownSuffix(ArchiveReplayObservation value) {
    final matched = value.matchedRows;
    final visible = value.visibleRows;
    if (matched == null || visible == null) return ' · 未显示数未知';
    final hidden = matched - visible;
    return hidden == 0 ? '' : ' · 旧版未显示 $hidden 条存档记录';
  }

  static String _kind(String kind) => switch (kind) {
    'crossing_observation' => '穿越观测',
    'same_anchor_diagnostic' => '相同缓存锚点',
    'lateral_recovery_report' => '侧向信号曾恢复',
    'lateral_not_recovered_report' => '侧向信号未恢复',
    'missing_crossing_report' => '没有保存的穿越定位',
    _ => '观测未标明',
  };

  static String _basis(String basis) => switch (basis) {
    'archived_shared_detection_fingerprint' => '检测留档的一组相同记录',
    'archived_single_window' => '检测留档的单窗口',
    'historical_factor_and_legacy_db' => '历史记录和旧版数据库',
    'historical_factor_only' => '仅历史记录',
    'legacy_db_no_crossing' => '旧版数据库未留穿越定位',
    _ => '依据未标明',
  };
}

class _SyntheticBody extends StatelessWidget {
  const _SyntheticBody(this.audit);
  final SyntheticEventAudit audit;

  @override
  Widget build(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text(
        '合成对照 · 不是开发留档',
        key: const ValueKey('development-audit-synthetic-badge'),
        style: Theme.of(context).textTheme.titleLarge,
      ),
      Text(
        '${audit.events.length} 个事件 · ${audit.observationCount} 条观测 · ${audit.clips.length} 个计划片段',
        key: const ValueKey('development-audit-synthetic-counts'),
      ),
      const Text('事件按合成审计的事件 ID 分行，不按片段合并，也不把重复观测算成新事件。'),
      for (final (index, event) in audit.events.indexed)
        Card(
          key: ValueKey('development-audit-event-$index'),
          margin: const EdgeInsets.only(top: 7),
          child: ListTile(
            title: Text(
              '事件 ${index + 1} · ${_time(event.anchorPts, audit.timeBase)}',
            ),
            subtitle: Text(
              '${event.observationCount} 条观测归在此事件 · ${event.decision.label}',
              key: ValueKey('development-audit-event-obs-$index'),
            ),
            trailing: Text(
              event.clipId == null
                  ? '不在计划'
                  : '计划片段 ${audit.clipNumber(event.clipId)}',
              key: ValueKey('development-audit-event-clip-$index'),
            ),
          ),
        ),
      const SizedBox(height: 12),
      Text(
        '默认计划快照：${audit.clips.length} 个片段 / ${audit.clips.fold<int>(0, (total, clip) => total + clip.eventIds.length)} 个事件；未实测导出。',
        key: const ValueKey('development-audit-default-plan'),
      ),
      const SizedBox(height: 8),
      if (audit.hints.isNotEmpty) const Text('区间提示不会改变已保存的选择或默认导出。'),
      for (final (index, hint) in audit.hints.indexed)
        ExpansionTile(
          key: ValueKey('development-audit-hint-$index'),
          tilePadding: EdgeInsets.zero,
          title: Text('区间提示 · ${hint.label}'),
          subtitle: Text(
            '${_time(hint.start, audit.timeBase)}–${_time(hint.end, audit.timeBase)} · 不是阶段确认',
          ),
          children: [
            ListTile(
              dense: true,
              title: const Text('此处只能查看依据。'),
              subtitle: Text(
                '相关事件 ${hint.eventIds.length} 个；支持窗口 ${hint.corroborationWindowCount} 个。',
              ),
            ),
          ],
        ),
    ],
  );

  static String _time(int pts, AuditTimeBase base) {
    final ms =
        ((BigInt.from(pts.abs()) *
            BigInt.from(base.numerator) *
            BigInt.from(1000)) ~/
        BigInt.from(base.denominator));
    final minutes = ms ~/ BigInt.from(60000);
    final seconds = ((ms ~/ BigInt.from(1000)) % BigInt.from(60))
        .toString()
        .padLeft(2, '0');
    final fraction = (ms % BigInt.from(1000)).toString().padLeft(3, '0');
    return '${pts < 0 ? "-" : ""}$minutes:$seconds.$fraction';
  }
}
