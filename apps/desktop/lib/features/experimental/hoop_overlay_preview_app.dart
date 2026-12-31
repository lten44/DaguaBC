import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';

import 'hoop_candidate_overlay.dart';
import 'verified_hoop_preview_broker.dart';

const hoopPreviewReceiptByteLimit = 16 * 1024 * 1024;
const hoopPreviewDemoSha256 =
    'a0dfe605bbb427ab8dcbf60b44028cff324bf041d6e27f19acf5cafccf60fa0d';

// Byte-identical compact JSON from p2.hoop_candidates.build_view on a
// three-frame synthetic fixture. No embedded image or real source identity.
const hoopPreviewDemoReceipt = r'''
{"candidates":[{"candidate_id":"cand-000001","hoop_id":"demo-side","lock_frame_id":"demo-a","lock_receipt_id":null,"median_confidence":0.88,"preview":{"box_id":"d","confidence":0.89,"frame_id":"demo-b","presentation_index":5,"pts_ticks":49500,"segment_id":"pre","xyxy":[895,272,986,305]},"role":"auxiliary","segment_id":"pre","stability":"multi_frame","support_count":2,"support_epoch":1,"support_frames":[{"box_id":"b","confidence":0.87,"frame_id":"demo-a","presentation_index":2,"pts_ticks":-4500,"segment_id":"pre","xyxy":[890,274,981,307]},{"box_id":"d","confidence":0.89,"frame_id":"demo-b","presentation_index":5,"pts_ticks":49500,"segment_id":"pre","xyxy":[895,272,986,305]}]},{"candidate_id":"cand-000002","hoop_id":"demo-main","lock_frame_id":"demo-a","lock_receipt_id":null,"median_confidence":0.815,"preview":{"box_id":"a","confidence":0.84,"frame_id":"demo-a","presentation_index":2,"pts_ticks":-4500,"segment_id":"pre","xyxy":[410,292,516,329]},"role":"competition","segment_id":"pre","stability":"multi_frame","support_count":2,"support_epoch":1,"support_frames":[{"box_id":"a","confidence":0.84,"frame_id":"demo-a","presentation_index":2,"pts_ticks":-4500,"segment_id":"pre","xyxy":[410,292,516,329]},{"box_id":"c","confidence":0.79,"frame_id":"demo-b","presentation_index":5,"pts_ticks":49500,"segment_id":"pre","xyxy":[415,290,521,327]}]},{"candidate_id":"cand-000003","hoop_id":null,"lock_frame_id":null,"lock_receipt_id":null,"median_confidence":0.99,"preview":{"box_id":"unknown","confidence":0.99,"frame_id":"demo-a","presentation_index":2,"pts_ticks":-4500,"segment_id":"pre","xyxy":[140,318,191,347]},"role":"unknown","segment_id":"pre","stability":"single_frame","support_count":1,"support_epoch":1,"support_frames":[{"box_id":"unknown","confidence":0.99,"frame_id":"demo-a","presentation_index":2,"pts_ticks":-4500,"segment_id":"pre","xyxy":[140,318,191,347]}]}],"frames":[{"boxes":[{"association_ambiguous":false,"candidate_id":"cand-000001","confidence":0.87,"hoop_id":"demo-side","id":"b","lock":{"hoop_id":"demo-side","role":"auxiliary"},"members":[{"confidence":0.87,"id":"b","xyxy":[890,274,981,307]}],"overlap_ambiguous":false,"role":"auxiliary","xyxy":[890,274,981,307]},{"association_ambiguous":false,"candidate_id":"cand-000002","confidence":0.84,"hoop_id":"demo-main","id":"a","lock":{"hoop_id":"demo-main","role":"competition"},"members":[{"confidence":0.84,"id":"a","xyxy":[410,292,516,329]}],"overlap_ambiguous":false,"role":"competition","xyxy":[410,292,516,329]},{"association_ambiguous":false,"candidate_id":"cand-000003","confidence":0.99,"hoop_id":null,"id":"unknown","lock":null,"members":[{"confidence":0.99,"id":"unknown","xyxy":[140,318,191,347]}],"overlap_ambiguous":false,"role":"unknown","xyxy":[140,318,191,347]}],"frame_id":"demo-a","motion":null,"observation":"observed","presentation_index":2,"pts_ticks":-4500,"raw_box_count":3,"segment_id":"pre","support_epoch":1,"support_epoch_start_reason":"declared_segment_start"},{"boxes":[{"association_ambiguous":false,"candidate_id":"cand-000001","confidence":0.89,"hoop_id":null,"id":"d","lock":null,"members":[{"confidence":0.89,"id":"d","xyxy":[895,272,986,305]}],"overlap_ambiguous":false,"role":"unknown","xyxy":[895,272,986,305]},{"association_ambiguous":false,"candidate_id":"cand-000002","confidence":0.79,"hoop_id":null,"id":"c","lock":null,"members":[{"confidence":0.79,"id":"c","xyxy":[415,290,521,327]}],"overlap_ambiguous":false,"role":"unknown","xyxy":[415,290,521,327]}],"frame_id":"demo-b","motion":{"dx":5,"dy":-2,"reliable":true},"observation":"observed","presentation_index":5,"pts_ticks":49500,"raw_box_count":2,"segment_id":"pre","support_epoch":1,"support_epoch_start_reason":null},{"boxes":[],"frame_id":"demo-c","motion":null,"observation":"decode_failed","presentation_index":6,"pts_ticks":108000,"raw_box_count":0,"segment_id":"post","support_epoch":2,"support_epoch_start_reason":"declared_segment_start"}],"independently_verified":false,"mode":"all_hoops_v1","origin":"synthetic","policy":{"duplicate_iou":0.85,"max_motion_axis_fraction":0.06,"max_sparse_support_gap_ms":3000,"minimum_multi_frame_support":2},"scan_id":"preview-demo","schema":"daguabc.hoop_candidates.report.v1","scope":"shadow_only","source":{"coordinate_space":"unrotated_full_decoded_raster_square_pixels","height":720,"pts_kind":"synthetic_pts","pts_origin_ticks":-4500,"revision_sha256":"1111111111111111111111111111111111111111111111111111111111111111","source_id":"synthetic-court-grid","stream_index":0,"time_base":[1,90000],"viewport_xyxy":[0,0,1280,720],"width":1280},"summary":{"candidate_groups":3,"frames_with_observed_boxes":2,"multi_frame_candidate_groups":2,"presentation_frames":3,"raw_box_rows":5,"reduced_box_rows":5,"role_counts_candidate_groups_not_physical_totals":{"auxiliary":1,"competition":1,"unknown":1}},"timestamp_provenance_verified":false,"view_extent":"full_frame_declared","warning":"Candidate rows only: not exhaustive hoop discovery, role determination, source PTS verification, ball tracking or accuracy evidence."}
''';

typedef HoopPreviewPickReceipt = Future<String?> Function();

/// Consume only bounded, strict UTF-8. A growing underlying stream cannot
/// bypass the limit. Neither this reader nor the presenter writes a file.
Future<String> readHoopPreviewReceipt(
  Stream<List<int>> chunks, {
  int maxBytes = hoopPreviewReceiptByteLimit,
}) async {
  if (maxBytes < 1 || maxBytes > hoopPreviewReceiptByteLimit) {
    throw ArgumentError.value(maxBytes, 'maxBytes');
  }
  final bytes = BytesBuilder(copy: true);
  await for (final chunk in chunks) {
    if (chunk.length > maxBytes - bytes.length) {
      throw const FormatException('JSON 回执超过读取上限');
    }
    bytes.add(chunk);
  }
  if (bytes.isEmpty) throw const FormatException('JSON 回执为空');
  return const Utf8Decoder().convert(bytes.takeBytes());
}

class HoopOverlayPreviewApp extends StatelessWidget {
  const HoopOverlayPreviewApp({
    super.key,
    required this.pickReceipt,
    this.trustedLaunch,
    this.broker = runHoopPreviewBroker,
  });

  final HoopPreviewPickReceipt pickReceipt;

  /// Only an explicitly authorized local host may supply these frozen pins.
  /// The normal alternate entry leaves them unset.
  final HoopPngTrustedLaunch? trustedLaunch;
  final HoopPreviewBroker broker;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'DaguaBC · 实验篮筐预览',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(useMaterial3: true, colorSchemeSeed: Colors.indigo),
      darkTheme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        colorSchemeSeed: Colors.indigo,
      ),
      home: _PreviewPage(
        pickReceipt: pickReceipt,
        trustedLaunch: trustedLaunch,
        broker: broker,
      ),
    );
  }
}

class _PreviewPage extends StatefulWidget {
  const _PreviewPage({
    required this.pickReceipt,
    required this.trustedLaunch,
    required this.broker,
  });

  final HoopPreviewPickReceipt pickReceipt;
  final HoopPngTrustedLaunch? trustedLaunch;
  final HoopPreviewBroker broker;

  @override
  State<_PreviewPage> createState() => _PreviewPageState();
}

class _PreviewPageState extends State<_PreviewPage> {
  bool _enabled = false;
  bool _loading = false;
  int _request = 0;
  int _selected = 0;
  String? _sourceLabel;
  String? _error;
  HoopOverlayDocument? _document;
  HoopOverlaySelection? _demoSelection;
  bool _documentPermitted = false;
  bool _verificationFailed = false;
  HoopPreviewCancellation? _verification;
  VerifiedHoopPreviewRaster? _verified;

  void _dropBackdrop() {
    _verification?.cancel();
    _verification = null;
    _verificationFailed = false;
    _verified?.dispose();
    _verified = null;
  }

  @override
  void didUpdateWidget(covariant _PreviewPage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(oldWidget.trustedLaunch, widget.trustedLaunch)) {
      _dropBackdrop();
      _documentPermitted = false;
    }
  }

  @override
  void dispose() {
    _dropBackdrop();
    super.dispose();
  }

  HoopPngFramePins? _eligiblePins() {
    final doc = _document;
    if (!_enabled || _loading || !_documentPermitted || doc == null)
      return null;
    final selected = doc.frames[_selected];
    final pins = widget.trustedLaunch?.frames[selected.key];
    return pins != null && pins.matches(doc, selected) ? pins : null;
  }

  Future<void> _showVerified() async {
    final launch = widget.trustedLaunch;
    final pins = _eligiblePins();
    if (launch == null || pins == null || _verification != null) return;
    final request = HoopPreviewCancellation();
    setState(() {
      _dropBackdrop();
      _verification = request;
    });
    VerifiedHoopPreviewRaster? raster;
    try {
      raster = await widget.broker(launch, pins, request);
      if (!mounted || !identical(_verification, request)) return;
      request.check();
      if (!identical(_eligiblePins(), pins) || !identical(raster.pins, pins)) {
        throw const FormatException('invalid verified backdrop');
      }
      setState(() {
        _verification = null;
        _verified = raster;
      });
      raster = null; // Ownership transferred to the active view.
    } catch (_) {
      if (mounted && identical(_verification, request)) {
        setState(() {
          _verification = null;
          _verificationFailed = true;
        });
      }
    } finally {
      raster?.dispose();
    }
  }

  void _disable() {
    setState(() {
      _request++;
      _enabled = false;
      _loading = false;
      _clear();
    });
  }

  void _clear() {
    _dropBackdrop();
    _documentPermitted = false;
    _selected = 0;
    _sourceLabel = null;
    _error = null;
    _document = null;
    _demoSelection = null;
  }

  void _apply(String text, String sourceLabel) {
    final decoded = HoopOverlayDocument.fromJson(text, optedIn: _enabled);
    setState(() {
      _clear();
      _document = decoded;
      _sourceLabel = sourceLabel;
      _documentPermitted = widget.trustedLaunch?.permitsDocument(text) ?? false;
    });
  }

  Future<void> _pick() async {
    if (!_enabled || _loading) return;
    final request = ++_request;
    setState(() {
      _dropBackdrop();
      _loading = true;
      _error = null;
    });
    try {
      final text = await widget.pickReceipt();
      if (!mounted || _request != request || !_enabled || text == null) return;
      _apply(text, '本地 JSON 回执');
    } catch (_) {
      // Do not echo an untrusted path, receipt content, or decoder exception.
      if (!mounted || _request != request || !_enabled) return;
      setState(() {
        _clear();
        _error =
            '没有读取到有效回执。请选择 16 MiB 以内的本地 UTF-8 JSON，'
            '且必须是受支持的 P2 版本。';
      });
    } finally {
      if (mounted && _request == request && _enabled) {
        setState(() => _loading = false);
      }
    }
  }

  void _selectFrame(int index) {
    final document = _document;
    if (document == null || index < 0 || index >= document.frames.length)
      return;
    setState(() {
      _dropBackdrop();
      _selected = index;
      _demoSelection = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    final document = _document;
    final raster = _verified;
    final pins = _eligiblePins();
    final backdrop = raster == null
        ? null
        : HoopOverlayBackdrop(
            frame: raster.pins.frame,
            visual: RawImage(
              key: const ValueKey('hoop-preview-verified-image'),
              image: raster.image,
              fit: BoxFit.fill,
            ),
          );
    return Scaffold(
      appBar: AppBar(title: const Text('DaguaBC · 实验篮筐预览')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 1150),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('独立只读预览。不会改变审核或导出。'),
                  const Text('交互方向：只在不确定时询问，不默认要求画篮筐。'),
                  const SizedBox(height: 12),
                  if (!_enabled) ...[
                    const Text('实验未启用，不会读取文件。'),
                    const SizedBox(height: 8),
                    FilledButton(
                      key: const ValueKey('hoop-preview-enable'),
                      onPressed: () => setState(() => _enabled = true),
                      child: const Text('启用本次实验预览'),
                    ),
                  ] else ...[
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: [
                        FilledButton(
                          key: const ValueKey('hoop-preview-synthetic'),
                          onPressed: _loading
                              ? null
                              : () => _apply(
                                  hoopPreviewDemoReceipt.trim(),
                                  '内置合成回执',
                                ),
                          child: const Text('打开合成示例'),
                        ),
                        OutlinedButton(
                          key: const ValueKey('hoop-preview-open'),
                          onPressed: _loading ? null : _pick,
                          child: Text(_loading ? '正在读取…' : '选择本地 JSON'),
                        ),
                        TextButton(
                          key: const ValueKey('hoop-preview-disable'),
                          onPressed: _disable,
                          child: const Text('关闭本次预览'),
                        ),
                      ],
                    ),
                    if (_error != null)
                      Padding(
                        padding: const EdgeInsets.only(top: 12),
                        child: Text(
                          _error!,
                          key: const ValueKey('hoop-preview-error'),
                          style: TextStyle(
                            color: Theme.of(context).colorScheme.error,
                          ),
                        ),
                      ),
                    if (document != null) ...[
                      const SizedBox(height: 14),
                      Text(
                        _sourceLabel!,
                        key: const ValueKey('hoop-preview-source'),
                      ),
                      if (backdrop == null)
                        const Text(
                          '没有核验过的原片底图，仅显示示意坐标。',
                          key: ValueKey('hoop-preview-schematic'),
                        )
                      else
                        Text(
                          raster!.pins.syntheticFixture ? '已核验合成底图' : '已核验本机底图',
                          key: const ValueKey('hoop-preview-verified-label'),
                        ),
                      if (pins != null && backdrop == null)
                        TextButton(
                          key: const ValueKey('hoop-preview-verify-frame'),
                          onPressed: _verification == null
                              ? _showVerified
                              : null,
                          child: Text(
                            _verification == null ? '查看核验底图' : '正在核验本机帧…',
                          ),
                        ),
                      if (_verificationFailed) const Text('这帧未能核验，仍只显示示意坐标。'),
                      const SizedBox(height: 10),
                      LayoutBuilder(
                        builder: (context, constraints) {
                          final list = _FrameList(
                            data: document,
                            selected: _selected,
                            onSelected: _selectFrame,
                            height: constraints.maxWidth >= 820 ? 425 : 135,
                          );
                          final canvas = Column(
                            mainAxisSize: MainAxisSize.min,
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              HoopCandidateOverlay(
                                document: document,
                                enabled: true,
                                frameIndex: _selected,
                                backdrop: backdrop,
                                onFrameChanged: _selectFrame,
                                onDemoSelect: (value) =>
                                    setState(() => _demoSelection = value),
                                stageHeight: constraints.maxWidth >= 820
                                    ? 310
                                    : 200,
                              ),
                              if (_demoSelection case final selection?)
                                Text(
                                  '仅演示：源刻度 ${selection.ptsTicks}，提名 '
                                  '${selection.detectionId}（未保存）',
                                  key: const ValueKey(
                                    'hoop-preview-demo-selection',
                                  ),
                                ),
                            ],
                          );
                          if (constraints.maxWidth < 820) {
                            return Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                list,
                                const SizedBox(height: 10),
                                canvas,
                              ],
                            );
                          }
                          return Row(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              SizedBox(width: 275, child: list),
                              const SizedBox(width: 16),
                              Expanded(child: canvas),
                            ],
                          );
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

class _FrameList extends StatelessWidget {
  const _FrameList({
    required this.data,
    required this.selected,
    required this.onSelected,
    required this.height,
  });

  final HoopOverlayDocument data;
  final int selected;
  final ValueChanged<int> onSelected;
  final double height;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: height,
      child: Card(
        margin: EdgeInsets.zero,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(12, 7, 12, 5),
              child: Text(
                '采样帧 · ${data.frames.length} 条',
                style: Theme.of(context).textTheme.labelLarge,
              ),
            ),
            Expanded(
              child: ListView.builder(
                key: const ValueKey('hoop-preview-frame-list'),
                primary: false,
                itemCount: data.frames.length,
                itemBuilder: (context, index) {
                  final frame = data.frames[index];
                  final reference = frame.key;
                  return ListTile(
                    key: ValueKey('hoop-preview-frame-$index'),
                    dense: true,
                    selected: index == selected,
                    title: Text(
                      reference == null
                          ? '合成时间线'
                          : '呈现序号 ${reference.presentationIndex}',
                    ),
                    subtitle: Text(
                      '源刻度 ${frame.ptsTicks} · ${frame.observation.label}'
                      '${reference == null ? "" : " · ${reference.frameId}"}',
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                    onTap: () => onSelected(index),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}
