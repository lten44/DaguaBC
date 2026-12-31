import 'package:flutter/material.dart';

import 'synthetic_workflow_model.dart';

/// A separate opt-in prototype. No production app route or file input.
class SyntheticWorkflowPreviewApp extends StatelessWidget {
  const SyntheticWorkflowPreviewApp({
    super.key,
    this.fixture = SyntheticWorkflowFixture.ambiguous,
  });

  final SyntheticWorkflowFixture fixture;

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'DaguaBC · 合成流程实验',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(useMaterial3: true, colorSchemeSeed: Colors.indigo),
    darkTheme: ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      colorSchemeSeed: Colors.indigo,
    ),
    home: SyntheticWorkflowPreviewPage(fixture: fixture),
  );
}

enum _Step { import, choose, review, export }

class SyntheticWorkflowPreviewPage extends StatefulWidget {
  const SyntheticWorkflowPreviewPage({
    super.key,
    this.fixture = SyntheticWorkflowFixture.ambiguous,
  });

  final SyntheticWorkflowFixture fixture;

  @override
  State<SyntheticWorkflowPreviewPage> createState() =>
      _SyntheticWorkflowPageState();
}

class _SyntheticWorkflowPageState extends State<SyntheticWorkflowPreviewPage> {
  _Step _step = _Step.import;
  SyntheticWorkflowSession? _session;
  bool _reopened = false;

  void _start() {
    final session = SyntheticWorkflowSession.start(widget.fixture);
    setState(() {
      _session = session;
      _step = session.initialScopeDecided ? _Step.review : _Step.choose;
    });
  }

  void _choose(String? hoop) {
    setState(() {
      _session = _session!.chooseInitialHoop(hoop);
      _step = _Step.review;
    });
  }

  void _record(String id, SyntheticReviewDecision decision) {
    setState(() => _session = _session!.record(id, decision));
  }

  void _jump(int exactPts) {
    setState(() => _session = _session!.jumpTo(exactPts));
  }

  void _showExport() {
    setState(() {
      _step = _Step.export;
      _reopened = false;
    });
  }

  void _reopenInMemory() {
    final decoded = SyntheticWorkflowSession.reopen(_session!.snapshot());
    setState(() {
      _session = decoded;
      _reopened = true;
    });
  }

  @override
  Widget build(BuildContext context) {
    final page = switch (_step) {
      _Step.import => _importPage(context),
      _Step.choose => _choice(context),
      _Step.review => _review(context, _session!),
      _Step.export => _export(context, _session!),
    };
    return Scaffold(
      appBar: AppBar(title: const Text('DaguaBC · 合成流程实验')),
      body: SafeArea(
        child: SingleChildScrollView(
          key: ValueKey('synthetic-workflow-page-${_step.name}'),
          padding: const EdgeInsets.all(24),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 780),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('只使用合成数据。不读录像、不写项目、不生成视频。'),
                  const SizedBox(height: 10),
                  Wrap(
                    spacing: 8,
                    children: [
                      _StepLabel(
                        name: '1 导入',
                        active: _step == _Step.import || _step == _Step.choose,
                      ),
                      _StepLabel(name: '2 复核', active: _step == _Step.review),
                      _StepLabel(name: '3 导出', active: _step == _Step.export),
                    ],
                  ),
                  const Divider(height: 26),
                  page,
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _importPage(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text('从样例开始', style: Theme.of(context).textTheme.headlineSmall),
      const Text('不需要画框。只有无法确认比赛筐的情况下，才会询问。'),
      const SizedBox(height: 14),
      FilledButton(
        key: const ValueKey('synthetic-workflow-import'),
        onPressed: _start,
        child: const Text('导入合成样例'),
      ),
    ],
  );

  Widget _choice(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text('哪个是比赛筐？', style: Theme.of(context).textTheme.headlineSmall),
      const Text('这段有两个候选。点选你确认的一个，不确定也可以跳过。'),
      const SizedBox(height: 14),
      Wrap(
        spacing: 10,
        children: [
          for (final entry in syntheticHoopLabels.entries)
            OutlinedButton(
              key: ValueKey('synthetic-workflow-select-${entry.key}'),
              onPressed: () => _choose(entry.key),
              child: Text(entry.value),
            ),
          TextButton(
            key: const ValueKey('synthetic-workflow-scope-skip'),
            onPressed: () => _choose(null),
            child: const Text('不确定，跳过这段'),
          ),
        ],
      ),
    ],
  );

  Widget _review(BuildContext context, SyntheticWorkflowSession session) {
    final wanted = session.pending.firstOrNull;
    final selected = syntheticHoopLabels[session.chosenHoopId];
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text('只看待复核片段', style: Theme.of(context).textTheme.headlineSmall),
        if (selected != null)
          Text(
            '首段已确认：$selected',
            key: const ValueKey('synthetic-workflow-scope'),
          )
        else
          const Text('首段未确认比赛筐。'),
        const SizedBox(height: 9),
        _ReviewCounts(session: session),
        if (session.currentSourcePts case final pts?)
          SelectableText(
            '合成位置 ${syntheticPtsLabel(pts)} · 精确源刻度 $pts',
            key: const ValueKey('synthetic-workflow-cursor'),
          ),
        const SizedBox(height: 10),
        if (wanted == null)
          const Text('没有待复核片段。未评估区间不代表没有进球。')
        else
          Card(
            margin: EdgeInsets.zero,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '待复核 · ${syntheticPtsLabel(wanted.pts)}',
                    key: ValueKey('synthetic-workflow-event-${wanted.id}'),
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(wanted.note),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 6,
                    children: [
                      FilledButton(
                        key: ValueKey('synthetic-workflow-keep-${wanted.id}'),
                        onPressed: () => _record(
                          wanted.id,
                          SyntheticReviewDecision.accepted,
                        ),
                        child: const Text('保留'),
                      ),
                      OutlinedButton(
                        key: ValueKey('synthetic-workflow-reject-${wanted.id}'),
                        onPressed: () => _record(
                          wanted.id,
                          SyntheticReviewDecision.rejected,
                        ),
                        child: const Text('排除'),
                      ),
                      TextButton(
                        key: ValueKey('synthetic-workflow-defer-${wanted.id}'),
                        onPressed: () => _record(
                          wanted.id,
                          SyntheticReviewDecision.deferred,
                        ),
                        child: const Text('稍后看'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        const SizedBox(height: 16),
        Text('未评估区间', style: Theme.of(context).textTheme.titleMedium),
        for (final gap in session.unassessedIntervals) _gap(gap),
        const SizedBox(height: 10),
        if (session.decisions.isNotEmpty)
          ExpansionTile(
            key: const ValueKey('synthetic-workflow-reviewed-disclosure'),
            tilePadding: EdgeInsets.zero,
            title: Text('已做决定 · ${session.decisions.length} 条'),
            children: [
              for (final event in session.events)
                if (session.decisions.containsKey(event.id))
                  ListTile(
                    key: ValueKey('synthetic-workflow-decided-${event.id}'),
                    dense: true,
                    title: Text(
                      '${syntheticPtsLabel(event.pts)} · ${session.decision(event.id).label}',
                    ),
                    subtitle: Text(event.note),
                    trailing: TextButton(
                      onPressed: () =>
                          _record(event.id, SyntheticReviewDecision.pending),
                      child: const Text('重新复核'),
                    ),
                  ),
            ],
          ),
        const SizedBox(height: 12),
        FilledButton(
          key: const ValueKey('synthetic-workflow-show-export'),
          onPressed: _showExport,
          child: const Text('查看模拟导出'),
        ),
      ],
    );
  }

  Widget _gap(SyntheticUnassessedInterval gap) => Card(
    key: ValueKey('synthetic-workflow-gap-${gap.startPts}'),
    margin: const EdgeInsets.only(top: 5),
    child: Padding(
      padding: const EdgeInsets.all(12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            '${syntheticPtsLabel(gap.startPts)} 至 ${syntheticPtsLabel(gap.endPts)}',
          ),
          Text(gap.reason),
          Text('${gap.reviewCandidateCount} 条复核候选；进球数未知'),
          TextButton(
            key: ValueKey('synthetic-workflow-jump-${gap.startPts}'),
            onPressed: () => _jump(gap.startPts),
            child: Text('定位 ${syntheticPtsLabel(gap.startPts)}'),
          ),
        ],
      ),
    ),
  );

  Widget _export(BuildContext context, SyntheticWorkflowSession session) {
    final retained = session.count(SyntheticReviewDecision.accepted);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text('模拟导出', style: Theme.of(context).textTheme.headlineSmall),
        Text(
          '$retained 条已保留片段会进入清单。',
          key: const ValueKey('synthetic-workflow-export-count'),
        ),
        const Text('排除、暂缓、待复核和未评估区间不会进入清单；不会生成任何视频。'),
        const SizedBox(height: 9),
        _ReviewCounts(session: session),
        ExpansionTile(
          key: const ValueKey('synthetic-workflow-manifest-disclosure'),
          tilePadding: EdgeInsets.zero,
          title: const Text('查看可复算清单'),
          children: [
            SelectableText(
              session.mockExportManifest(),
              key: const ValueKey('synthetic-workflow-manifest'),
            ),
          ],
        ),
        ExpansionTile(
          tilePadding: EdgeInsets.zero,
          title: const Text('验证关闭后重开'),
          children: [
            OutlinedButton(
              key: const ValueKey('synthetic-workflow-reopen'),
              onPressed: _reopenInMemory,
              child: const Text('用内存快照重开'),
            ),
            if (_reopened) const Text('已从内存快照恢复，没有写入文件。'),
          ],
        ),
        TextButton(
          key: const ValueKey('synthetic-workflow-back-to-review'),
          onPressed: () => setState(() => _step = _Step.review),
          child: const Text('回到复核'),
        ),
      ],
    );
  }
}

class _ReviewCounts extends StatelessWidget {
  const _ReviewCounts({required this.session});

  final SyntheticWorkflowSession session;

  @override
  Widget build(BuildContext context) => Wrap(
    spacing: 7,
    runSpacing: 4,
    children: [
      for (final state in SyntheticReviewDecision.values)
        Chip(label: Text('${state.label} ${session.count(state)}')),
      Chip(label: Text('未评估区间 ${session.unassessedIntervals.length}')),
    ],
  );
}

class _StepLabel extends StatelessWidget {
  const _StepLabel({required this.name, required this.active});

  final String name;
  final bool active;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Chip(
      label: Text(name),
      backgroundColor: active ? colors.primaryContainer : colors.surface,
    );
  }
}
