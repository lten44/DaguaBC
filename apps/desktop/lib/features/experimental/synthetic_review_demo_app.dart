import 'dart:ui' as ui;

import 'package:flutter/material.dart';

import 'hoop_candidate_overlay.dart';
import 'synthetic_review_court.dart';
import 'synthetic_workflow_preview_app.dart';

/// An alternate, self-contained app. No imports from the production shell,
/// file picker, local project service, encoder, broker runner or network.
class SyntheticReviewDemoApp extends StatelessWidget {
  const SyntheticReviewDemoApp({super.key});

  static const title = 'DaguaBC · 合成试玩';

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: title,
    debugShowCheckedModeBanner: false,
    theme: ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      colorSchemeSeed: const Color(0xffffb76d),
      scaffoldBackgroundColor: const Color(0xff111923),
      fontFamily: 'Microsoft YaHei UI',
    ),
    home: const _DemoMenu(),
  );
}

class _DemoMenu extends StatelessWidget {
  const _DemoMenu();

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text(SyntheticReviewDemoApp.title)),
    body: _Layout(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('本机交互样例 · 不使用真实比赛'),
          const SizedBox(height: 12),
          Text('从导入到成片清单', style: Theme.of(context).textTheme.headlineMedium),
          const SizedBox(height: 8),
          const Text('不先画框。有歧义时才确认；机位变了没覆盖到，就直接标成未评估。'),
          const SizedBox(height: 24),
          FilledButton.icon(
            key: const ValueKey('synthetic-demo-workflow'),
            onPressed: () => Navigator.of(context).push<void>(
              MaterialPageRoute<void>(
                builder: (_) => const SyntheticWorkflowPreviewPage(),
              ),
            ),
            icon: const Icon(Icons.play_arrow),
            label: const Text('试玩 导入 → 复核 → 导出'),
          ),
          const SizedBox(height: 10),
          OutlinedButton.icon(
            key: const ValueKey('synthetic-demo-court'),
            onPressed: () => Navigator.of(context).push<void>(
              MaterialPageRoute<void>(builder: (_) => const _DemoCourtPage()),
            ),
            icon: const Icon(Icons.sports_basketball_outlined),
            label: const Text('看看篮筐候选'),
          ),
          const SizedBox(height: 24),
          const Text('只用内置合成数据。不会打开个人文件、保存项目或生成视频。'),
        ],
      ),
    ),
  );
}

class _Layout extends StatelessWidget {
  const _Layout({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) => SafeArea(
    child: SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(24, 16, 24, 28),
      child: Align(
        alignment: Alignment.topCenter,
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 800),
          child: SizedBox(width: double.infinity, child: child),
        ),
      ),
    ),
  );
}

class _DemoCourtPage extends StatefulWidget {
  const _DemoCourtPage();

  @override
  State<_DemoCourtPage> createState() => _DemoCourtPageState();
}

class _DemoCourtPageState extends State<_DemoCourtPage> {
  HoopOverlayDocument? _document;
  ui.Image? _image;
  int _frame = 0;
  int _generation = 0;
  bool _busy = false;
  bool _failed = false;

  @override
  void initState() {
    super.initState();
    try {
      _document = SyntheticReviewCourt.document();
    } on FormatException {
      // Never substitute a different receipt if the fixed one fails.
    }
  }

  @override
  void dispose() {
    _generation++;
    _image?.dispose();
    super.dispose();
  }

  void _choose(int frame) {
    if (_frame == frame) return;
    setState(() {
      _generation++;
      _image?.dispose();
      _image = null;
      _frame = frame;
      _busy = false;
      _failed = false;
    });
  }

  Future<void> _showStill() async {
    final doc = _document;
    final frame = _frame;
    if (doc == null ||
        _busy ||
        _image != null ||
        !SyntheticReviewCourt.matches(doc, frame)) {
      return;
    }
    final generation = ++_generation;
    setState(() {
      _busy = true;
      _failed = false;
    });
    ui.Image? still;
    try {
      still = await SyntheticReviewCourt.verifiedStill(doc, frame);
      if (!mounted || _generation != generation) return;
      setState(() {
        _image = still;
        _busy = false;
      });
      still = null; // Active page now owns this RAM-only image.
    } catch (_) {
      if (mounted && _generation == generation) {
        setState(() {
          _busy = false;
          _failed = true;
        });
      }
    } finally {
      still?.dispose();
    }
  }

  @override
  Widget build(BuildContext context) {
    final doc = _document;
    final image = _image;
    final eligible = doc != null && SyntheticReviewCourt.matches(doc, _frame);
    return Scaffold(
      appBar: AppBar(title: const Text('篮筐候选 · 合成试玩')),
      body: _Layout(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('只在不确定时询问，不默认要求画篮筐。'),
            const SizedBox(height: 7),
            const Text('这里的篮筐和机位由样例预设，不代表自动识别成绩。'),
            const SizedBox(height: 14),
            if (doc == null)
              const Text('内置样例校验未通过，未显示候选或底图。')
            else ...[
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: [
                  ChoiceChip(
                    key: const ValueKey('synthetic-demo-frame-before'),
                    label: const Text('开场视角'),
                    selected: _frame == 0,
                    onSelected: (_) => _choose(0),
                  ),
                  ChoiceChip(
                    key: const ValueKey('synthetic-demo-frame-after'),
                    label: const Text('机位变化后'),
                    selected: _frame == 1,
                    onSelected: (_) => _choose(1),
                  ),
                ],
              ),
              const SizedBox(height: 9),
              if (image != null)
                const Text(
                  '已核对内置合成画面，不是比赛原片。',
                  key: ValueKey('synthetic-demo-verified'),
                )
              else
                const Text(
                  '当前只显示坐标示意，没有比赛画面。',
                  key: ValueKey('synthetic-demo-schematic'),
                ),
              if (_frame == 1)
                const Text(
                  '机位变化后的范围未评估，不沿用开场篮筐。',
                  key: ValueKey('synthetic-demo-gap'),
                ),
              if (eligible && image == null)
                TextButton(
                  key: const ValueKey('synthetic-demo-show-still'),
                  onPressed: _busy ? null : _showStill,
                  child: Text(_busy ? '核对合成画面中…' : '显示内置合成画面'),
                ),
              if (_failed) const Text('合成画面未能核对，继续显示示意。'),
              const SizedBox(height: 8),
              HoopCandidateOverlay(
                document: doc,
                enabled: true,
                frameIndex: _frame,
                stageHeight: MediaQuery.sizeOf(context).width >= 720
                    ? 300
                    : 190,
                backdrop: image == null
                    ? null
                    : HoopOverlayBackdrop(
                        frame: SyntheticReviewCourt.pinnedFrame,
                        visual: RawImage(
                          key: const ValueKey('synthetic-demo-still'),
                          image: image,
                          filterQuality: FilterQuality.medium,
                          fit: BoxFit.fill,
                        ),
                      ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
