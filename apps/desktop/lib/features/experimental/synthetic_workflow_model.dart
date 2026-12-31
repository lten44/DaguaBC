import 'dart:convert';

enum SyntheticReviewDecision {
  pending('待复核'),
  accepted('已保留'),
  rejected('已排除'),
  deferred('暂缓');

  const SyntheticReviewDecision(this.label);
  final String label;
}

class SyntheticReviewEvent {
  const SyntheticReviewEvent({
    required this.id,
    required this.hoopId,
    required this.pts,
    required this.startPts,
    required this.endPts,
    required this.note,
  });

  final String id;
  final String hoopId;
  final int pts;
  final int startPts;
  final int endPts;
  final String note;
}

/// A stretch of source time that was NOT reviewed. It is not an event and can
/// never be written as one. In particular, 0 generated candidates is not a
/// measurement of how many actual baskets are in a stretch.
class SyntheticUnassessedInterval {
  const SyntheticUnassessedInterval(this.startPts, this.endPts, this.reason);

  final int startPts;
  final int endPts;
  final String reason;
  int get reviewCandidateCount => 0;
}

/// Frozen metadata for the UI smoke only; not a production analysis result.
enum SyntheticWorkflowFixture {
  ambiguous('synthetic-ambiguous-bump-v1', null),
  alreadyConfirmed('synthetic-confirmed-bump-v1', 'hoop-a');

  const SyntheticWorkflowFixture(this.id, this.confirmedHoopId);
  final String id;
  final String? confirmedHoopId;
}

const syntheticClockRate = 90000;
const syntheticMockSource = 'synthetic-demo-no-media';
const syntheticHoopLabels = {'hoop-a': '候选 A', 'hoop-b': '候选 B'};
const syntheticBumpGap = SyntheticUnassessedInterval(
  3262500, // 00:36.250 at exact synthetic 1/90000 s ticks.
  4401000, // 00:48.900
  '镜头偏移后原比赛筐无法确认。没有用更近的候选替代它。',
);
const _initialGap = SyntheticUnassessedInterval(
  0,
  3262500,
  '这一机位段没有确认比赛筐，未作评估。',
);

const _examples = [
  SyntheticReviewEvent(
    id: 'r-approach',
    hoopId: 'hoop-a',
    pts: 742500,
    startPts: 562500,
    endPts: 877500,
    note: '球从筐口通过；证据仅用于演示。',
  ),
  SyntheticReviewEvent(
    id: 'r-bounce',
    hoopId: 'hoop-a',
    pts: 1350000,
    startPts: 1170000,
    endPts: 1485000,
    note: '球擦到框外，模拟误收。',
  ),
  SyntheticReviewEvent(
    id: 'r-occluded',
    hoopId: 'hoop-a',
    pts: 2070000,
    startPts: 1890000,
    endPts: 2205000,
    note: '筐口被遮挡，合成信息不足。',
  ),
  SyntheticReviewEvent(
    id: 'r-side',
    hoopId: 'hoop-b',
    pts: 2700000,
    startPts: 2520000,
    endPts: 2835000,
    note: '仅在明确选择候选 B 后才出现的另一条合成提名。',
  ),
];

/// This is intentionally only a bounded synthetic session. It cannot ingest
/// user files, project paths, interval definitions, or real export settings.
class SyntheticWorkflowSession {
  SyntheticWorkflowSession._({
    required this.fixture,
    required this.initialScopeDecided,
    required this.chosenHoopId,
    required Map<String, SyntheticReviewDecision> decisions,
    required this.currentSourcePts,
  }) : decisions = Map.unmodifiable(decisions);

  factory SyntheticWorkflowSession.start(SyntheticWorkflowFixture fixture) =>
      SyntheticWorkflowSession._(
        fixture: fixture,
        initialScopeDecided: fixture.confirmedHoopId != null,
        chosenHoopId: fixture.confirmedHoopId,
        decisions: const {},
        currentSourcePts: null,
      );

  final SyntheticWorkflowFixture fixture;
  final bool initialScopeDecided;
  final String? chosenHoopId;
  final Map<String, SyntheticReviewDecision> decisions;
  final int? currentSourcePts;

  String? get activeHoopAfterBump => null;

  List<SyntheticReviewEvent> get events => [
    for (final event in _examples)
      if (event.hoopId == chosenHoopId) event,
  ];

  List<SyntheticUnassessedInterval> get unassessedIntervals => [
    if (initialScopeDecided && chosenHoopId == null) _initialGap,
    syntheticBumpGap,
  ];

  SyntheticReviewDecision decision(String id) =>
      decisions[id] ?? SyntheticReviewDecision.pending;

  List<SyntheticReviewEvent> get pending => [
    for (final event in events)
      if (decision(event.id) == SyntheticReviewDecision.pending) event,
  ];

  int count(SyntheticReviewDecision status) =>
      events.where((event) => decision(event.id) == status).length;

  SyntheticWorkflowSession chooseInitialHoop(String? hoopId) {
    if (initialScopeDecided ||
        (hoopId != null && !syntheticHoopLabels.containsKey(hoopId))) {
      throw StateError('只能显式选择一次首段比赛筐');
    }
    return SyntheticWorkflowSession._(
      fixture: fixture,
      initialScopeDecided: true,
      chosenHoopId: hoopId,
      decisions: const {},
      currentSourcePts: null,
    );
  }

  SyntheticWorkflowSession record(String id, SyntheticReviewDecision status) {
    if (!initialScopeDecided || !events.any((event) => event.id == id)) {
      throw StateError('不能复核不存在或未经评估的事件');
    }
    final next = Map<String, SyntheticReviewDecision>.of(decisions);
    if (status == SyntheticReviewDecision.pending) {
      next.remove(id);
    } else {
      next[id] = status;
    }
    return SyntheticWorkflowSession._(
      fixture: fixture,
      initialScopeDecided: initialScopeDecided,
      chosenHoopId: chosenHoopId,
      decisions: next,
      currentSourcePts: currentSourcePts,
    );
  }

  SyntheticWorkflowSession jumpTo(int exactSourcePts) {
    if (!initialScopeDecided ||
        !(events.any((event) => event.pts == exactSourcePts) ||
            unassessedIntervals.any((gap) => gap.startPts == exactSourcePts))) {
      throw StateError('没有这个精确的合成源锚点');
    }
    return SyntheticWorkflowSession._(
      fixture: fixture,
      initialScopeDecided: initialScopeDecided,
      chosenHoopId: chosenHoopId,
      decisions: decisions,
      currentSourcePts: exactSourcePts,
    );
  }

  /// Pure, reproducible snapshot. No timestamp, generated ID, history log, or
  /// serialization side effect is used.
  String snapshot() => jsonEncode({
    'schema': 'daguabc.synthetic_workflow.snapshot.v1',
    'fixture_id': fixture.id,
    'scope_decided': initialScopeDecided,
    'chosen_hoop_id': chosenHoopId,
    'cursor_source_pts': currentSourcePts,
    'decisions': {
      for (final event in events)
        if (decisions.containsKey(event.id))
          event.id: decisions[event.id]!.name,
    },
  });

  factory SyntheticWorkflowSession.reopen(String json) {
    if (json.length > 32768) throw const FormatException('合成快照过大');
    final report = jsonDecode(json);
    const keys = {
      'schema',
      'fixture_id',
      'scope_decided',
      'chosen_hoop_id',
      'cursor_source_pts',
      'decisions',
    };
    if (report is! Map<String, dynamic> ||
        report.length != keys.length ||
        !report.keys.every(keys.contains) ||
        report['schema'] != 'daguabc.synthetic_workflow.snapshot.v1') {
      throw const FormatException('不支持的合成快照');
    }
    final fixture = switch (report['fixture_id']) {
      'synthetic-ambiguous-bump-v1' => SyntheticWorkflowFixture.ambiguous,
      'synthetic-confirmed-bump-v1' =>
        SyntheticWorkflowFixture.alreadyConfirmed,
      _ => throw const FormatException('未知的合成样例'),
    };
    final scoped = report['scope_decided'];
    final hoop = report['chosen_hoop_id'];
    final saved = report['decisions'];
    final cursor = report['cursor_source_pts'];
    if (scoped is! bool ||
        (hoop != null && !syntheticHoopLabels.containsKey(hoop)) ||
        saved is! Map<String, dynamic> ||
        (cursor != null && cursor is! int)) {
      throw const FormatException('合成快照字段无效');
    }
    var restored = SyntheticWorkflowSession.start(fixture);
    if (restored.initialScopeDecided) {
      if (!scoped || hoop != restored.chosenHoopId) {
        throw const FormatException('快照不能更换已确认的合成筐');
      }
    } else if (scoped) {
      restored = restored.chooseInitialHoop(hoop as String?);
    } else if (hoop != null || cursor != null || saved.isNotEmpty) {
      throw const FormatException('未选择机位段时不能有已恢复记录');
    }
    for (final entry in saved.entries) {
      final status = switch (entry.value) {
        'accepted' => SyntheticReviewDecision.accepted,
        'rejected' => SyntheticReviewDecision.rejected,
        'deferred' => SyntheticReviewDecision.deferred,
        _ => throw const FormatException('未知复核状态'),
      };
      try {
        restored = restored.record(entry.key, status);
      } on StateError {
        throw const FormatException('已有复核记录不属于指定合成段');
      }
    }
    if (cursor != null) {
      try {
        restored = restored.jumpTo(cursor as int);
      } on StateError {
        throw const FormatException('旧锚点不是有效的合成源位置');
      }
    }
    return restored;
  }

  /// An accepted-only mock manifest, never an encoding or filesystem request.
  String mockExportManifest() {
    if (!initialScopeDecided) throw StateError('请先决定初始合成范围');
    return const JsonEncoder.withIndent('  ').convert({
      'schema': 'daguabc.synthetic_workflow.mock_export.v1',
      'scope': 'synthetic_only_never_encode',
      'source_id': syntheticMockSource,
      'time_base': [1, syntheticClockRate],
      'entries': [
        for (final event in events)
          if (decision(event.id) == SyntheticReviewDecision.accepted)
            {
              'event_id': event.id,
              'hoop_id': event.hoopId,
              'camera_epoch_id': 'fixed-before-bump',
              'anchor_pts': event.pts,
              'start_pts': event.startPts,
              'end_pts': event.endPts,
            },
      ],
    });
  }
}

String syntheticPtsLabel(int pts) {
  final milliseconds = (pts * 1000) ~/ syntheticClockRate;
  final minutes = (milliseconds ~/ 60000).toString().padLeft(2, '0');
  final seconds = (milliseconds ~/ 1000 % 60).toString().padLeft(2, '0');
  final fraction = (milliseconds % 1000).toString().padLeft(3, '0');
  return '$minutes:$seconds.$fraction';
}
