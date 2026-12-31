import 'dart:convert';

import 'package:crypto/crypto.dart';

const developmentAuditMaxBytes = 512 * 1024;
const developmentReplaySchema = 'daguabc.development-replay.v1';
const syntheticAuditSchema = 'daguabc.rapid-basket-advice.v1';
const _maxExactTick = 9007199254740991;
final _hashPattern = RegExp(r'^[a-f0-9]{64}$');
final _idPattern = RegExp(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,103}$');

sealed class EventAuditDocument {
  const EventAuditDocument();

  static EventAuditDocument parse(String json) {
    final root = _map(_strictJson(json));
    return switch (root['schema']) {
      developmentReplaySchema => ArchiveReplayAudit._parse(root),
      syntheticAuditSchema => SyntheticEventAudit._parse(root),
      _ => throw const FormatException('unsupported audit schema'),
    };
  }
}

final class ArchiveReplayAudit extends EventAuditDocument {
  const ArchiveReplayAudit._(
    this.projectDate,
    this.historical,
    this.observations,
    this.unboundGroups,
    this.fromArchive,
  );

  final String projectDate;
  final ArchiveReplayHistorical? historical;
  final List<ArchiveReplayObservation> observations;
  final int unboundGroups;
  final bool fromArchive;

  static ArchiveReplayAudit _parse(Map<String, Object?> root) {
    _keys(
      root,
      'schema origin scope case_id project_date historical shadow truth',
    );
    final origin = _enum(root['origin'], 'development_archives synthetic');
    _require(root['scope'] == 'development_only_not_independent_accuracy');
    _archiveId(root['case_id']);
    final date = _date(root['project_date']);
    final truth = _map(
      root['truth'],
      'physical_truth phase native_pts actual_a_q_e held_out',
    );
    _require(
      truth['physical_truth'] == 'unknown' &&
          truth['phase'] == 'unknown' &&
          truth['native_pts'] == 'not_established' &&
          truth['actual_a_q_e'] == 'not_measured' &&
          truth['held_out'] == false,
    );
    final historic = root['historical'] == null
        ? null
        : ArchiveReplayHistorical._parse(root['historical']);
    final shadow = _map(
      root['shadow'],
      'observations unbound_groups changes_default_selection',
    );
    _require(shadow['changes_default_selection'] == false);
    final obsIds = <String>{};
    final observations = <ArchiveReplayObservation>[];
    for (final raw in _list(shadow['observations'], 500)) {
      final row = _map(
        raw,
        'observation_id kind cache_anchor_ms_decimal matched_rows legacy_visible_rows basis physical_outcome phase can_auto_keep',
      );
      _require(
        row['physical_outcome'] == 'unknown' &&
            row['phase'] == 'unknown' &&
            row['can_auto_keep'] == false &&
            obsIds.add(_archiveId(row['observation_id'])),
      );
      final kind = _enum(
        row['kind'],
        'crossing_observation same_anchor_diagnostic lateral_recovery_report lateral_not_recovered_report missing_crossing_report',
      );
      final basis = _enum(
        row['basis'],
        'archived_shared_detection_fingerprint archived_single_window historical_factor_and_legacy_db historical_factor_only legacy_db_no_crossing',
      );
      final anchor = _decimalOrNull(row['cache_anchor_ms_decimal']);
      final matched = _nullableCount(row['matched_rows']);
      final visible = _nullableCount(row['legacy_visible_rows']);
      if (historic == null)
        _require(
          basis == 'historical_factor_only' &&
              matched == null &&
              visible == null,
        );
      // Equal cached times can be different retained evidence groups.
      if (matched != null && visible != null) _require(visible <= matched);
      if (matched != null && historic != null)
        _require(matched <= historic.matching);
      if (visible != null && historic != null)
        _require(visible <= historic.visible);
      observations.add(
        ArchiveReplayObservation._(anchor, matched, visible, kind, basis),
      );
    }
    return ArchiveReplayAudit._(
      date,
      historic,
      List.unmodifiable(observations),
      _count(shadow['unbound_groups']),
      origin == 'development_archives',
    );
  }
}

final class ArchiveReplayHistorical {
  const ArchiveReplayHistorical._(
    this.matching,
    this.visible,
    this.modelMade,
    this.humanExcluded,
    this.storedCrossingAnchors,
    this.activeBatchCounts,
  );
  final int matching;
  final int visible;
  final int modelMade;
  final int humanExcluded;
  final int storedCrossingAnchors;
  final List<int> activeBatchCounts;

  static ArchiveReplayHistorical _parse(Object? input) {
    final m = _map(
      input,
      'matching_rows visible_rows visible_model_made visible_human_excluded stored_crossing_anchor_rows active_batch_counts',
    );
    final matching = _count(m['matching_rows']);
    final visible = _count(m['visible_rows']);
    final model = _count(m['visible_model_made']);
    final excluded = _count(m['visible_human_excluded']);
    final anchors = _count(m['stored_crossing_anchor_rows']);
    // The archive carries each complete active merge group that touches the
    // case window. Its total size is bounded by the producer, not by matching.
    final batches = _list(
      m['active_batch_counts'],
      100,
    ).map((size) => _integer(size, 1, 160)).toList();
    _require(
      visible <= matching &&
          model <= visible &&
          excluded <= visible &&
          anchors <= matching,
    );
    return ArchiveReplayHistorical._(
      matching,
      visible,
      model,
      excluded,
      anchors,
      List.unmodifiable(batches),
    );
  }
}

final class ArchiveReplayObservation {
  const ArchiveReplayObservation._(
    this.cacheMs,
    this.matchedRows,
    this.visibleRows,
    this.kind,
    this.basis,
  );

  /// Cached milliseconds are evidence labels only, never a valid seek target.
  final String? cacheMs;
  final int? matchedRows;
  final int? visibleRows;
  final String kind;
  final String basis;
}

typedef AuditTimeBase = ({int numerator, int denominator});

enum SyntheticAuditDecision {
  pending('待处理'),
  accepted('已保留'),
  rejected('已排除'),
  deferred('暂缓');

  const SyntheticAuditDecision(this.label);
  final String label;
}

final class SyntheticAuditEvent {
  const SyntheticAuditEvent._(
    this.id,
    this.anchorPts,
    this.hoop,
    this.camera,
    this.decision,
    this.observationCount,
    this.clipId,
    this.exclusion,
  );
  final String id;
  final int anchorPts;
  final String hoop;
  final String camera;
  final SyntheticAuditDecision decision;
  final int observationCount;
  final String? clipId;
  final String? exclusion;
}

final class SyntheticAuditClip {
  const SyntheticAuditClip._(this.id, this.start, this.end, this.eventIds);
  final String id;
  final int start;
  final int end;
  final List<String> eventIds;
}

final class SyntheticAuditHint {
  const SyntheticAuditHint._(
    this.start,
    this.end,
    this.label,
    this.eventIds,
    this.corroborationWindowCount,
  );
  final int start;
  final int end;
  final String label;
  final List<String> eventIds;
  final int corroborationWindowCount;
}

final class SyntheticEventAudit extends EventAuditDocument {
  const SyntheticEventAudit._(
    this.timeBase,
    this.events,
    this.clips,
    this.hints,
    this.observationCount,
    this.planSha,
  );

  final AuditTimeBase timeBase;
  final List<SyntheticAuditEvent> events;
  final List<SyntheticAuditClip> clips;
  final List<SyntheticAuditHint> hints;
  final int observationCount;
  final String planSha;

  int? clipNumber(String? id) {
    if (id == null) return null;
    return clips.indexWhere((clip) => clip.id == id) + 1;
  }

  static SyntheticEventAudit _parse(Map<String, Object?> root) {
    _keys(
      root,
      'schema scope origin independently_verified snapshot_sha256 phase_report_sha256 test_thresholds pair_diagnostics interval_review_cards review default_export_plan unchanged_default_export_plan_sha256 default_export_effect warning report_sha256',
    );
    _require(
      root['scope'] == 'context_advice_only' &&
          root['origin'] == 'synthetic' &&
          root['independently_verified'] == false &&
          root['default_export_effect'] == 'none',
    );
    _digest(root['snapshot_sha256']);
    _digest(root['phase_report_sha256']);
    final reportSha = _digest(root['report_sha256']);
    final body = Map<String, Object?>.of(root)..remove('report_sha256');
    _require(_digestValue(body) == reportSha);
    final plan = _map(
      root['default_export_plan'],
      'schema policy origin encoded_output_status game_id run_id source clip_count event_count event_ids clips exclusions warning',
    );
    final planSha = _digest(root['unchanged_default_export_plan_sha256']);
    _require(
      plan['schema'] == 'daguabc.default-export-plan.v1' &&
          plan['origin'] == 'synthetic' &&
          plan['encoded_output_status'] == 'not_measured' &&
          _digestValue(plan) == planSha,
    );
    final source = _map(
      plan['source'],
      'source_id revision_sha256 stream_index time_base start_pts end_pts',
    );
    _id(source['source_id']);
    _digest(source['revision_sha256']);
    _integer(source['stream_index'], 0, 65535);
    final wholeStart = _tick(source['start_pts']);
    final wholeEnd = _tick(source['end_pts']);
    _require(wholeStart < wholeEnd);
    final rawTime = _list(source['time_base'], 2);
    _require(rawTime.length == 2);
    final timeBase = (
      numerator: _integer(rawTime[0], 1, 1000000000),
      denominator: _integer(rawTime[1], 1, 1000000000),
    );
    final review = _map(
      root['review'],
      'events coverage unresolved_proposals surfaces summary',
    );
    final events = <String, SyntheticAuditEvent>{};
    final observations = <String>{};
    for (final raw in _list(review['events'], 500)) {
      final row = _map(raw);
      final id = _prefixedHash(row['event_id'], 'evt-');
      final pts = _integer(row['anchor_pts'], wholeStart, wholeEnd - 1);
      final proposals = _uniqueIds(row['proposal_ids'], 100);
      _require(!events.containsKey(id) && proposals.every(observations.add));
      final decision = SyntheticAuditDecision.values.byName(
        _enum(row['decision'], 'accepted pending rejected deferred'),
      );
      final clipId = row['planned_clip_id'] == null
          ? null
          : _prefixedHash(row['planned_clip_id'], 'clip-');
      final exclusion = row['default_export_exclusion'] == null
          ? null
          : _id(row['default_export_exclusion']);
      final badge = _map(row['phase_advice']);
      _require(
        badge['default_filter_changed'] == false &&
            (clipId == null
                ? exclusion != null
                : exclusion == null &&
                      decision == SyntheticAuditDecision.accepted),
      );
      if (clipId != null)
        _require(
          row['role'] == 'competition' && row['coverage_state'] == 'assessed',
        );
      events[id] = SyntheticAuditEvent._(
        id,
        pts,
        _id(row['hoop_id']),
        _id(row['camera_epoch_id']),
        decision,
        proposals.length,
        clipId,
        exclusion,
      );
    }
    var unresolved = 0;
    for (final raw in _list(review['unresolved_proposals'], 1000)) {
      final row = _map(raw);
      _require(observations.add(_id(row['proposal_id'])));
      unresolved++;
    }
    final summary = _map(review['summary']);
    _require(
      _count(summary['proposals']) == observations.length &&
          _count(summary['unresolved_proposals']) == unresolved &&
          _count(summary['physical_events_declared']) == events.length,
    );
    final clips = <SyntheticAuditClip>[];
    final clipIds = <String>{};
    final plannedEvents = <String>[];
    final plannedSet = <String>{};
    for (final raw in _list(plan['clips'], 500)) {
      final clip = _map(
        raw,
        'start_pts end_pts camera_epoch_id clip_id event_ids members',
      );
      final clipId = _prefixedHash(clip['clip_id'], 'clip-');
      final camera = _id(clip['camera_epoch_id']);
      final left = _integer(clip['start_pts'], wholeStart, wholeEnd - 1);
      final right = _integer(clip['end_pts'], left + 1, wholeEnd);
      final eventIds = _uniqueIds(clip['event_ids'], 500);
      final members = _list(clip['members'], 500);
      _require(
        clipIds.add(clipId) &&
            eventIds.isNotEmpty &&
            members.length == eventIds.length,
      );
      for (var i = 0; i < members.length; i++) {
        final m = _map(
          members[i],
          'event_id anchor_pts hoop_id camera_epoch_id',
        );
        final event = events[eventIds[i]];
        _require(
          event != null &&
              m['event_id'] == event.id &&
              plannedSet.add(event.id) &&
              _tick(m['anchor_pts']) == event.anchorPts &&
              event.anchorPts >= left &&
              event.anchorPts < right &&
              m['hoop_id'] == event.hoop &&
              m['camera_epoch_id'] == event.camera &&
              event.camera == camera &&
              event.clipId == clipId,
        );
      }
      plannedEvents.addAll(eventIds);
      clips.add(
        SyntheticAuditClip._(clipId, left, right, List.unmodifiable(eventIds)),
      );
    }
    final excluded = <String>{};
    for (final raw in _list(plan['exclusions'], 500)) {
      final row = _map(raw, 'event_id reason');
      final event = events[_id(row['event_id'])];
      _require(
        event != null &&
            event.clipId == null &&
            excluded.add(event.id) &&
            row['reason'] == event.exclusion,
      );
    }
    final allPlanned = _uniqueIds(plan['event_ids'], 500);
    _require(
      _count(plan['clip_count']) == clips.length &&
          _count(plan['event_count']) == plannedEvents.length &&
          _sameValues(allPlanned, plannedEvents) &&
          plannedEvents.length + excluded.length == events.length,
    );
    final hints = <SyntheticAuditHint>[];
    final hintIds = <String>{};
    final lastHintEnd = <String, int>{};
    for (final raw in _list(root['interval_review_cards'], 200)) {
      final row = _map(
        raw,
        'camera_epoch_id start_pts end_pts pair_ids hoop_ids related_physical_event_ids corroboration_window_ids phase_hint requires_one_interval_review auto_confirmed card_id',
      );
      final id = _prefixedHash(row['card_id'], 'rapid-advice-');
      final episode = _id(row['camera_epoch_id']);
      final left = _integer(row['start_pts'], wholeStart, wholeEnd - 1);
      final right = _integer(row['end_pts'], left + 1, wholeEnd);
      final relatedIds = _uniqueIds(row['related_physical_event_ids'], 500);
      final hoops = _uniqueIds(row['hoop_ids'], 100).toSet();
      final pairs = _uniqueIds(row['pair_ids'], 100);
      final evidence = _uniqueIds(row['corroboration_window_ids'], 100);
      _require(
        hintIds.add(id) &&
            left >= (lastHintEnd[episode] ?? wholeStart) &&
            row['requires_one_interval_review'] == true &&
            row['auto_confirmed'] == false &&
            relatedIds.length >= 2 &&
            pairs.isNotEmpty &&
            hoops.isNotEmpty,
      );
      lastHintEnd[episode] = right;
      final matchedHoops = <String>{};
      for (final eid in relatedIds) {
        final event = events[eid];
        _require(
          event != null &&
              event.camera == episode &&
              event.anchorPts >= left &&
              event.anchorPts < right &&
              hoops.contains(event.hoop),
        );
        matchedHoops.add(event!.hoop);
      }
      _require(matchedHoops.length == hoops.length);
      final hint = switch (row['phase_hint']) {
        'warmup' => '可能是热身',
        'between_games' => '可能是两场之间',
        'unknown' => '阶段未明',
        _ => throw const FormatException('unsupported phase hint'),
      };
      hints.add(
        SyntheticAuditHint._(
          left,
          right,
          hint,
          List.unmodifiable(relatedIds),
          evidence.length,
        ),
      );
    }
    return SyntheticEventAudit._(
      timeBase,
      List.unmodifiable(events.values),
      List.unmodifiable(clips),
      List.unmodifiable(hints),
      observations.length,
      planSha,
    );
  }
}

Map<String, Object?> _map(Object? value, [String? keys]) {
  _require(value is Map<String, Object?>);
  final result = value as Map<String, Object?>;
  if (keys != null) _keys(result, keys);
  return result;
}

void _keys(Map<String, Object?> m, String expected) {
  final keys = expected.split(' ');
  _require(m.length == keys.length && keys.every(m.containsKey));
}

List<Object?> _list(Object? value, int max) {
  _require(value is List<Object?> && value.length <= max);
  return value as List<Object?>;
}

String _enum(Object? value, String permitted) {
  _require(value is String && permitted.split(' ').contains(value));
  return value as String;
}

String _id(Object? value) {
  _require(value is String && _idPattern.stringMatch(value) == value);
  return value as String;
}

String _digest(Object? value) {
  _require(value is String && _hashPattern.stringMatch(value) == value);
  return value as String;
}

String _prefixedHash(Object? value, String prefix) {
  _require(value is String && value.startsWith(prefix));
  final text = value as String;
  _digest(text.substring(prefix.length));
  return text;
}

int _integer(Object? value, int lo, int hi) {
  _require(value is int && lo <= value && value <= hi);
  return value as int;
}

int _count(Object? value) => _integer(value, 0, 1000000);
int? _nullableCount(Object? value) => value == null ? null : _count(value);
int _tick(Object? value) => _integer(value, -_maxExactTick, _maxExactTick);

String _archiveId(Object? value) {
  _require(
    value is String &&
        RegExp(r'^[a-z][a-z0-9-]{0,63}$').stringMatch(value) == value,
  );
  return value as String;
}

String _date(Object? value) =>
    _enum(value, '2026-11-19 2026-12-03 2026-12-09 2026-12-10');

String? _decimalOrNull(Object? value) {
  if (value == null) return null;
  _require(
    value is String &&
        RegExp(r'^[0-9]{1,8}\.[0-9]$').stringMatch(value) == value,
  );
  final text = value as String;
  _require(double.parse(text) <= 86400000.0);
  return text;
}

List<String> _uniqueIds(Object? value, int max) {
  final ids = _list(value, max).map(_id).toList();
  _require(ids.toSet().length == ids.length);
  return ids;
}

bool _sameValues(List<String> left, List<String> right) =>
    left.length == right.length &&
    List.generate(left.length, (i) => left[i] == right[i]).every((x) => x);

Object? _strictJson(String input) {
  _require(
    input.length <= developmentAuditMaxBytes &&
        utf8.encode(input).length <= developmentAuditMaxBytes,
  );
  final compact = StringBuffer();
  var quoted = false;
  var escaped = false;
  var depth = 0;
  for (final c in input.codeUnits) {
    if (quoted) {
      compact.writeCharCode(c);
      if (escaped) {
        escaped = false;
      } else if (c == 92) {
        escaped = true;
      } else if (c == 34) {
        quoted = false;
      }
    } else {
      if (c == 34) quoted = true;
      if (c == 123 || c == 91) depth++;
      if (c == 125 || c == 93) depth--;
      _require(depth >= 0 && depth <= 16);
      if (c != 9 && c != 10 && c != 13 && c != 32) compact.writeCharCode(c);
    }
  }
  _require(!quoted && depth == 0);
  final normalized = compact.toString();
  final decoded = jsonDecode(normalized);
  // The two machine schemas use normal ASCII keys, strings and exact numbers.
  // Reencode to reject duplicate keys (which jsonDecode alone discards).
  _require(jsonEncode(decoded) == normalized);
  return decoded;
}

Object? _canonical(Object? value) {
  if (value is Map<String, Object?>) {
    final keys = value.keys.toList()..sort();
    return {for (final key in keys) key: _canonical(value[key])};
  }
  if (value is List<Object?>) return value.map(_canonical).toList();
  return value;
}

String _digestValue(Object? value) =>
    sha256.convert(utf8.encode(jsonEncode(_canonical(value)))).toString();

void _require(bool predicate) {
  if (!predicate)
    throw const FormatException('invalid or inconsistent development audit');
}
