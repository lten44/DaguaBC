/// 导出页的剪辑统计。审核候选不构成完整的投篮出手记录。
class GameStats {
  const GameStats({
    required this.candidateCount,
    required this.keptCount,
    required this.unreviewedCount,
    required this.manuallyExcludedCount,
    required this.rimRejectedCount,
    required this.playerCounts,
    required this.unassignedCount,
    required this.timeBuckets,
  });

  final int candidateCount;

  /// 包含未审核但仍在导出选择中的候选。
  final int keptCount;
  final int unreviewedCount;
  final int manuallyExcludedCount;

  /// 篮筐检查自动排除的候选。
  final int rimRejectedCount;

  /// 按球员汇总的保留片段。
  final List<({String id, String name, int index, int count})> playerCounts;
  final int unassignedCount;
  final List<({int? segment, int startMinute, int endMinute, int count})>
  timeBuckets;

  double? get candidateRetention =>
      candidateCount == 0 ? null : keptCount / candidateCount;
}

const _bucketMinutes = 10;

bool _isExcluded(Map<String, dynamic> candidate) =>
    candidate['selection_status']?.toString() == 'excluded' ||
    candidate['review_status']?.toString() == 'excluded';

GameStats computeGameStats(
  List<Map<String, dynamic>> candidates,
  List<Map<String, dynamic>> players,
) {
  var kept = 0;
  var unreviewed = 0;
  var manual = 0;
  var rim = 0;
  var unassigned = 0;
  final perPlayer = <String, int>{};
  final buckets = <(int?, int), int>{};
  for (final candidate in candidates) {
    if (_isExcluded(candidate)) {
      if (candidate['review_reason']?.toString() == 'auto_rim_check') {
        rim++;
      } else {
        manual++;
      }
      continue;
    }
    kept++;
    if (candidate['review_status']?.toString() == 'pending') unreviewed++;
    final playerId = candidate['player_id']?.toString();
    if (playerId == null || playerId.isEmpty) {
      unassigned++;
    } else {
      perPlayer[playerId] = (perPlayer[playerId] ?? 0) + 1;
    }
    final eventMs = (candidate['event_time_ms'] as num?)?.toInt() ?? 0;
    final key = (
      (candidate['segment'] as num?)?.toInt(),
      eventMs ~/ (_bucketMinutes * 60000),
    );
    buckets[key] = (buckets[key] ?? 0) + 1;
  }
  final playerCounts = [
    for (var index = 0; index < players.length; index++)
      if (perPlayer[players[index]['id']?.toString()] case final int count)
        (
          id: players[index]['id'].toString(),
          name: players[index]['name']?.toString() ?? '',
          index: index,
          count: count,
        ),
  ]..sort((a, b) => b.count.compareTo(a.count));
  // 每段补齐没有保留片段的时间桶。
  final lastBucket = <int?, int>{};
  for (final key in buckets.keys) {
    final last = lastBucket[key.$1];
    if (last == null || key.$2 > last) lastBucket[key.$1] = key.$2;
  }
  final segments = lastBucket.keys.toList()
    ..sort((a, b) => (a ?? 0).compareTo(b ?? 0));
  final bucketKeys = [
    for (final segment in segments)
      for (var index = 0; index <= lastBucket[segment]!; index++) (segment, index),
  ];
  return GameStats(
    candidateCount: candidates.length,
    keptCount: kept,
    unreviewedCount: unreviewed,
    manuallyExcludedCount: manual,
    rimRejectedCount: rim,
    playerCounts: playerCounts,
    unassignedCount: unassigned,
    timeBuckets: [
      for (final key in bucketKeys)
        (
          segment: key.$1,
          startMinute: key.$2 * _bucketMinutes,
          endMinute: (key.$2 + 1) * _bucketMinutes,
          count: buckets[key] ?? 0,
        ),
    ],
  );
}
