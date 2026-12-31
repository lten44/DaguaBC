import 'dart:convert';

import 'package:flutter/material.dart';

const _capture = 'daguabc.auto-roi.capture.v1';
const _manifest = 'daguabc.hoop_candidates.v1';
const _report = 'daguabc.hoop_candidates.report.v1';
const _timeline = 'daguabc.hoop_timeline.report.v1';
const _square = 'unrotated_full_decoded_raster_square_pixels';
const _unknownSar = 'unrotated_decoded_raster_display_sar_unknown';
const _limit = 9007199254740991;
final _safeId = RegExp(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$');
final _hash = RegExp(r'^[a-fA-F0-9]{64}$');

enum HoopOverlayRole {
  unknown('角色未确认'),
  competition('比赛筐'),
  auxiliary('旁筐');

  const HoopOverlayRole(this.label);
  final String label;
}

enum HoopObservation {
  observed('已采样'),
  notSampled('未采样'),
  decodeFailed('解码失败'),
  outOfFrame('不在画面内'),
  occluded('遮挡');

  const HoopObservation(this.label);
  final String label;
}

typedef HoopFrameKey = ({
  String sourceRevision,
  int streamIndex,
  String frameId,
  int presentationIndex,
  int ptsTicks,
});

@immutable
class HoopOverlayDetection {
  const HoopOverlayDetection._(
    this.id,
    this.sourceRect,
    this.role,
    this.declaredHoopId,
    this.confidence,
    this.ambiguous,
  );

  /// A detection row ID on one frame, not a physical hoop identifier.
  final String id;
  final Rect sourceRect;
  final HoopOverlayRole role;
  final String? declaredHoopId;
  final double? confidence;
  final bool ambiguous;
}

@immutable
class HoopOverlayFrame {
  const HoopOverlayFrame._({
    required this.key,
    required this.ptsTicks,
    required this.observation,
    required this.boxes,
  });

  /// Null for the synthetic timeline, which does not bind an original frame.
  final HoopFrameKey? key;
  final int ptsTicks;
  final HoopObservation observation;
  final List<HoopOverlayDetection> boxes;
}

/// Display-only projection, never a second backend validator or ROI decision.
/// Input is already in memory; this does not read files, run a model, infer
/// frame IDs from timestamps, or trust sparse support-group roles on a frame.
@immutable
class HoopOverlayDocument {
  const HoopOverlayDocument._({
    required this.sourceSize,
    required this.observedViewport,
    required this.frames,
    required this.displayCalibrated,
    required this.synthetic,
    required this.timeBase,
  });

  final Size sourceSize;
  final Rect observedViewport;
  final List<HoopOverlayFrame> frames;
  final bool displayCalibrated;
  final bool synthetic;
  final ({int numerator, int denominator}) timeBase;

  static HoopOverlayDocument fromJson(String json, {required bool optedIn}) {
    if (!optedIn) {
      throw const FormatException('未启用实验篮筐视图');
    }
    if (json.length > 16 * 1024 * 1024) {
      throw const FormatException('实验清单过大');
    }
    return HoopOverlayDocument.fromMap(_map(jsonDecode(json)), optedIn: true);
  }

  static HoopOverlayDocument fromMap(
    Map<String, Object?> document, {
    required bool optedIn,
  }) {
    if (!optedIn) {
      throw const FormatException('未启用实验篮筐视图');
    }
    final schema = document['schema'];
    final capture = schema == _capture;
    final report = schema == _report;
    final timeline = schema == _timeline;
    if (!(capture || report || timeline || schema == _manifest)) {
      throw const FormatException('不支持的实验篮筐数据版本');
    }

    final source = timeline ? document : _map(document['source']);
    final width = _integer(source['width'], 1, 100000);
    final height = _integer(source['height'], 1, 100000);
    final extent = Rect.fromLTWH(0, 0, width.toDouble(), height.toDouble());
    final viewport = timeline ? extent : _rect(source['viewport_xyxy'], extent);
    final time = _list(source['time_base'], 2);
    if (time.length != 2) throw const FormatException('缺少整数源时间基');
    final timeBase = (
      numerator: _integer(time[0], 1, 1000000000),
      denominator: _integer(time[1], 1, 1000000000),
    );

    late final bool synthetic;
    late final bool calibrated;
    String? revision;
    int? stream;
    if (timeline) {
      _require(
        document['split'] == 'synthetic' && document['scope'] == 'shadow_only',
        '只支持影子合成时间线',
      );
      calibrated = synthetic = true;
    } else {
      _id(source['source_id']);
      revision = _sha(source['revision_sha256']);
      stream = _integer(source['stream_index'], 0, 65535);
      _integer(source['pts_origin_ticks'], -_limit, _limit);
      final coordinates = source['coordinate_space'];
      if (capture) {
        _require(document['scope'] == 'opt_in_shadow_capture', '缺少影子采集范围');
        _id(document['capture_receipt_id']);
        final geometry = _map(document['geometry']);
        final flag = geometry['display_calibrated'];
        final mode = _map(document['detector'])['mode'];
        _require(
          mode == 'local_onnx' || mode == 'injected_test_stub',
          '未知采集来源',
        );
        synthetic = mode == 'injected_test_stub';
        final sar = geometry['source_sar'];
        calibrated =
            flag == true &&
            coordinates == _square &&
            geometry['source_sar_status'] == 'explicit_square' &&
            sar is List &&
            sar.length == 2 &&
            sar[0] == 1 &&
            sar[1] == 1;
        _require(
          calibrated ||
              (flag == false &&
                  coordinates == _unknownSar &&
                  geometry['coded_pixel_diagnostic_opt_in'] == true &&
                  document['candidate_manifest'] == null),
          '显示几何声明不一致',
        );
        _require(source['pts_kind'] == 'container_pts', '采集必须保留解码源时间');
        // Capture frames contain nominations, not locks. We intentionally do
        // not import possible group/role data from the nested manifest.
      } else {
        calibrated = coordinates == _square;
        _require(calibrated, '缺少明确的方像素源坐标');
        if (report) {
          _require(
            document['scope'] == 'shadow_only' &&
                document['mode'] == 'all_hoops_v1',
            '缺少影子候选范围',
          );
        }
        _id(document['scan_id']);
        final origin = document['origin'];
        _require(origin == 'synthetic' || origin == 'retained', '未知候选来源');
        synthetic = origin == 'synthetic';
        _require(
          source['pts_kind'] == (synthetic ? 'synthetic_pts' : 'container_pts'),
          '候选来源和时间基冲突',
        );
        if (!synthetic) {
          _id(document['capture_receipt_id']);
          _sha(document['detector_revision_sha256']);
        }
      }
    }

    final frames = <HoopOverlayFrame>[];
    final frameIds = <String>{};
    final roles = <String, HoopOverlayRole>{};
    var previousIndex = -1;
    int? previousPts;
    var totalBoxes = 0;
    final frameRows = _list(document['frames'], capture ? 12 : 10000);
    _require(frameRows.isNotEmpty, '没有可显示的采样帧');
    for (final rawFrame in frameRows) {
      final frame = _map(rawFrame);
      final pts = _integer(
        frame[timeline ? 'source_pts' : 'pts_ticks'],
        -_limit,
        _limit,
      );
      _require(previousPts == null || pts > previousPts, '源时间必须严格递增');
      previousPts = pts;
      HoopFrameKey? key;
      if (!timeline) {
        final id = _id(frame['frame_id']);
        final index = _integer(frame['presentation_index'], 0, _limit);
        _require(index > previousIndex && frameIds.add(id), '源帧引用不唯一');
        previousIndex = index;
        key = (
          sourceRevision: revision!,
          streamIndex: stream!,
          frameId: id,
          presentationIndex: index,
          ptsTicks: pts,
        );
      }
      final state = switch (frame['observation'] ?? 'observed') {
        'observed' => HoopObservation.observed,
        'not_sampled' => HoopObservation.notSampled,
        'decode_failed' => HoopObservation.decodeFailed,
        'out_of_frame' => HoopObservation.outOfFrame,
        'occluded' => HoopObservation.occluded,
        _ => throw const FormatException('未知的帧观测状态'),
      };
      final rowIds = <String>{};
      final oneFrameHoops = <String>{};
      final boxRows = _list(frame['boxes'], 128);
      totalBoxes += boxRows.length;
      _require(totalBoxes <= 100000, '候选提名过多');
      _require(
        state == HoopObservation.observed || boxRows.isEmpty,
        '缺失观测不能附带猜测框',
      );
      final detections = <HoopOverlayDetection>[];
      for (final rawBox in boxRows) {
        final row = _map(rawBox);
        final id = _id(row['id']);
        _require(rowIds.add(id), '同帧候选编号重复');
        final coordinates = _rect(row['xyxy'], viewport);
        final confidence = timeline ? null : _number(row['confidence'], 0, 1);
        var role = HoopOverlayRole.unknown;
        String? hoopId;
        final lock = row['lock'];
        if (timeline) {
          if (row['role'] != 'unknown') {
            _require(
              row['identity_source'] == 'explicit' ||
                  row['identity_source'] == 'tracked',
              '时间线角色没有明确来源',
            );
            role = _role(row['role']);
            hoopId = _id(row['hoop_id']);
          } else {
            _require(row['hoop_id'] == null, '未确认角色不能含物理筐编号');
          }
        } else if (!capture && lock != null) {
          final declared = _map(lock);
          role = _role(declared['role']);
          hoopId = _id(declared['hoop_id']);
          if (!synthetic) _id(declared['receipt_id']);
        }
        if (report) {
          _require(
            row['role'] == role.name && row['hoop_id'] == hoopId,
            '逐帧角色不能由候选组代替',
          );
        }
        if (hoopId != null) {
          _require(
            oneFrameHoops.add(hoopId) &&
                roles.putIfAbsent(hoopId, () => role) == role,
            '物理筐角色冲突',
          );
        }
        detections.add(
          HoopOverlayDetection._(
            id,
            coordinates,
            role,
            hoopId,
            confidence,
            row['ambiguous_geometry'] == true ||
                row['association_ambiguous'] == true ||
                row['overlap_ambiguous'] == true,
          ),
        );
      }
      frames.add(
        HoopOverlayFrame._(
          key: key,
          ptsTicks: pts,
          observation: state,
          boxes: List.unmodifiable(detections),
        ),
      );
    }
    return HoopOverlayDocument._(
      sourceSize: extent.size,
      observedViewport: viewport,
      frames: List.unmodifiable(frames),
      displayCalibrated: calibrated,
      synthetic: synthetic,
      timeBase: timeBase,
    );
  }
}

/// Caller-supplied full-size raster presentation. The widget never loads a
/// source or interprets a filename; it only checks the reported identity.
@immutable
class HoopOverlayBackdrop {
  const HoopOverlayBackdrop({required this.frame, required this.visual});
  final HoopFrameKey frame;
  final Widget visual;
}

@immutable
class HoopOverlaySelection {
  const HoopOverlaySelection._({
    required this.frameIndex,
    required this.frame,
    required this.ptsTicks,
    required this.detectionId,
  });

  final int frameIndex;
  final HoopFrameKey? frame;
  final int ptsTicks;

  /// Only this visible row. Nothing here authorizes a lock or export.
  final String detectionId;
}

/// Unwired internal view. A parent opts in for one display and may listen for
/// demo selections. This widget does not persist or mutate any model or store.
class HoopCandidateOverlay extends StatelessWidget {
  const HoopCandidateOverlay({
    super.key,
    required this.document,
    this.enabled = false,
    this.frameIndex = 0,
    this.backdrop,
    this.onFrameChanged,
    this.onDemoSelect,
    this.stageHeight = 260,
  }) : assert(stageHeight > 0 && stageHeight < double.infinity);

  final HoopOverlayDocument document;
  final bool enabled;
  final int frameIndex;
  final HoopOverlayBackdrop? backdrop;
  final ValueChanged<int>? onFrameChanged;
  final ValueChanged<HoopOverlaySelection>? onDemoSelect;
  final double stageHeight;

  /// Keep the same BoxFit.contain geometry for the raster and all nominations.
  static Rect containedRaster(Rect stage, Size source) =>
      Alignment.center.inscribe(
        applyBoxFit(BoxFit.contain, source, stage.size).destination,
        stage,
      );

  static Rect project(Rect pixels, Rect raster, Size source) {
    final x = raster.width / source.width;
    final y = raster.height / source.height;
    return Rect.fromLTRB(
      raster.left + pixels.left * x,
      raster.top + pixels.top * y,
      raster.left + pixels.right * x,
      raster.top + pixels.bottom * y,
    );
  }

  @override
  Widget build(BuildContext context) {
    if (!enabled) return const Text('实验篮筐视图未启用');
    if (frameIndex < 0 || frameIndex >= document.frames.length) {
      return const Text('该源帧不可用，未绘制候选框');
    }
    final frame = document.frames[frameIndex];
    final provided = backdrop;
    final matchingBackdrop = provided != null && frame.key == provided.frame;
    final source = document.sourceSize;
    final calibrated = document.displayCalibrated;
    final cropped = document.observedViewport != Offset.zero & source;
    final colors = Theme.of(context).colorScheme;
    void emit(HoopOverlayDetection row) {
      onDemoSelect?.call(
        HoopOverlaySelection._(
          frameIndex: frameIndex,
          frame: frame.key,
          ptsTicks: frame.ptsTicks,
          detectionId: row.id,
        ),
      );
    }

    Color roleColor(HoopOverlayRole role) => switch (role) {
      HoopOverlayRole.unknown => colors.tertiary,
      HoopOverlayRole.competition => colors.primary,
      HoopOverlayRole.auxiliary => colors.secondary,
    };
    final canSelect = calibrated && onDemoSelect != null;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          document.synthetic ? '合成实验 · 只读提名' : '实验 · 只读提名',
          style: Theme.of(context).textTheme.titleMedium,
        ),
        const Text('选择仅用于演示，不确认比赛筐，不修改审核或导出。'),
        if (cropped) const Text('仅观测所声明裁剪区域；范围外无法判断。'),
        if (calibrated && !matchingBackdrop)
          Text(provided != null ? '底图与该源帧不匹配，仅显示示意坐标。' : '未提供匹配源帧底图，仅显示示意坐标。'),
        if (!calibrated) const Text('显示未校准：源文件像素宽高比未知，不能绘制叠加框或选择。'),
        Wrap(
          spacing: 4,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            if (onFrameChanged != null)
              IconButton(
                tooltip: '上一采样帧',
                onPressed: frameIndex == 0
                    ? null
                    : () => onFrameChanged!(frameIndex - 1),
                icon: const Icon(Icons.chevron_left),
              ),
            Text(
              '采样 ${frameIndex + 1}/${document.frames.length} · '
              '源刻度 ${frame.ptsTicks} × ${document.timeBase.numerator}/'
              '${document.timeBase.denominator} 秒',
            ),
            if (onFrameChanged != null)
              IconButton(
                tooltip: '下一采样帧',
                onPressed: frameIndex + 1 == document.frames.length
                    ? null
                    : () => onFrameChanged!(frameIndex + 1),
                icon: const Icon(Icons.chevron_right),
              ),
          ],
        ),
        if (calibrated)
          SizedBox(
            height: stageHeight,
            child: LayoutBuilder(
              builder: (context, constraints) {
                final width = constraints.hasBoundedWidth
                    ? constraints.maxWidth
                    : stageHeight * source.aspectRatio;
                if (width <= 0) return const SizedBox.shrink();
                final raster = containedRaster(
                  Rect.fromLTWH(0, 0, width, stageHeight),
                  source,
                );
                return SizedBox(
                  width: width,
                  child: ColoredBox(
                    color: colors.surfaceContainerHighest,
                    child: Stack(
                      key: const ValueKey('hoop-overlay-stage'),
                      fit: StackFit.expand,
                      children: [
                        Positioned.fromRect(
                          rect: raster,
                          child: ColoredBox(
                            key: const ValueKey('hoop-overlay-raster'),
                            color: colors.surface,
                            child: matchingBackdrop ? provided.visual : null,
                          ),
                        ),
                        if (cropped)
                          Positioned.fromRect(
                            rect: project(
                              document.observedViewport,
                              raster,
                              source,
                            ),
                            child: IgnorePointer(
                              child: DecoratedBox(
                                decoration: BoxDecoration(
                                  border: Border.all(color: colors.outline),
                                ),
                              ),
                            ),
                          ),
                        for (final row in frame.boxes)
                          Positioned.fromRect(
                            rect: project(row.sourceRect, raster, source),
                            child: GestureDetector(
                              key: ValueKey('hoop-overlay-box-${row.id}'),
                              excludeFromSemantics: true,
                              behavior: HitTestBehavior.opaque,
                              onTap: canSelect ? () => emit(row) : null,
                              child: DecoratedBox(
                                decoration: BoxDecoration(
                                  border: Border.all(
                                    color: roleColor(row.role),
                                    width: row.role == HoopOverlayRole.unknown
                                        ? 1.5
                                        : 2,
                                  ),
                                ),
                              ),
                            ),
                          ),
                      ],
                    ),
                  ),
                );
              },
            ),
          ),
        Text(
          frame.observation == HoopObservation.observed
              ? '本帧提名 ${frame.boxes.length} 条（不是物理篮筐数量）'
              : '本帧${frame.observation.label}，不推断是否有篮筐',
        ),
        if (frame.boxes.isNotEmpty)
          ConstrainedBox(
            constraints: const BoxConstraints(maxHeight: 152),
            child: ListView.builder(
              primary: false,
              shrinkWrap: true,
              itemCount: frame.boxes.length,
              itemBuilder: (context, index) {
                final row = frame.boxes[index];
                final label = [
                  row.role.label,
                  if (row.declaredHoopId != null) row.declaredHoopId!,
                  if (row.ambiguous) '匹配有歧义',
                  if (row.confidence != null)
                    '检测 ${(row.confidence! * 100).round()}%',
                ].join(' · ');
                return ListTile(
                  key: ValueKey('hoop-overlay-row-${row.id}'),
                  dense: true,
                  leading: Icon(Icons.crop_free, color: roleColor(row.role)),
                  title: Text('提名 ${row.id}'),
                  subtitle: Text(label),
                  onTap: canSelect ? () => emit(row) : null,
                );
              },
            ),
          ),
      ],
    );
  }
}

void _require(bool valid, String message) {
  if (!valid) throw FormatException(message);
}

Map<String, Object?> _map(Object? value) {
  if (value is Map<String, Object?>) return value;
  throw const FormatException('预期实验对象');
}

List<Object?> _list(Object? value, int limit) {
  if (value is List<Object?> && value.length <= limit) return value;
  throw const FormatException('实验列表无效或过长');
}

String _id(Object? value) {
  if (value is String && _safeId.hasMatch(value)) return value;
  throw const FormatException('缺少预期的匿名引用');
}

String _sha(Object? value) {
  if (value is String && _hash.hasMatch(value)) return value.toLowerCase();
  throw const FormatException('缺少源或模型版本摘要');
}

int _integer(Object? value, int min, int max) {
  if (value is int && value >= min && value <= max) return value;
  throw const FormatException('整数源引用超出范围');
}

double _number(Object? value, double min, double max) {
  if (value is num && value.isFinite && value >= min && value <= max) {
    return value.toDouble();
  }
  throw const FormatException('观测坐标或置信度无效');
}

Rect _rect(Object? value, Rect viewport) {
  final edges = _list(value, 4);
  _require(edges.length == 4, '篮筐框必须为四个边');
  final rect = Rect.fromLTRB(
    _number(edges[0], viewport.left, viewport.right),
    _number(edges[1], viewport.top, viewport.bottom),
    _number(edges[2], viewport.left, viewport.right),
    _number(edges[3], viewport.top, viewport.bottom),
  );
  _require(rect.width > 0 && rect.height > 0, '篮筐框没有正面积');
  return rect;
}

HoopOverlayRole _role(Object? value) => switch (value) {
  'competition' => HoopOverlayRole.competition,
  'auxiliary' => HoopOverlayRole.auxiliary,
  _ => throw const FormatException('不支持的篮筐角色'),
};
