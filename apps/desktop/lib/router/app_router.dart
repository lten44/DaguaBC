import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../components/cs_scaffold.dart';
import '../core/app_log.dart';
import '../core/inherited_workspace.dart';
import '../features/export/export_screen.dart';
import '../features/home/home_screen.dart';
import '../features/import_video/import_video_screen.dart';
import '../features/review/inherited_highlights.dart';
import '../providers/export_output_picker.dart';
import '../providers/playback_coordinator.dart';
import '../features/review/review_screen.dart';
import '../providers/project_state.dart';

/// 全局 GoRouter。
///
/// 继承工程在已有四个分支之后追加个人集锦，保留原有分支编号。导航通过
/// `context.go('/review')` 等触发。
///
/// 页面数据统一来自 projectProvider。
final Provider<GoRouter> appRouterProvider = Provider<GoRouter>((ref) {
  final router = _buildRouter();
  _logNavigation(ref, router);
  ref.onDispose(router.dispose);
  return router;
});

/// 切页面时写一行：去了哪、当时项目里有几个视频/候选、分析和导出状态。
/// 排查「点了没反应/跳错页」时先看这条线。
void _logNavigation(Ref ref, GoRouter router) {
  String? last;
  router.routerDelegate.addListener(() {
    final path = router.routerDelegate.currentConfiguration.uri.path;
    if (path == last) return;
    final from = last;
    last = path;
    final state = ref.read(projectProvider);
    appLog(
      'info',
      'nav',
      '${from ?? '(启动)'} → $path videos=${state.videos.length} '
          'candidates=${state.candidates.length} job=${state.job?['state']} '
          'export=${state.exportJob?['state']} busy=${state.busy}',
    );
  });
}

GoRouter _buildRouter() => GoRouter(
  initialLocation: '/home',
  routes: <RouteBase>[
    StatefulShellRoute.indexedStack(
      builder: (context, _, shell) => CsScaffold(shell: shell),
      branches: <StatefulShellBranch>[
        StatefulShellBranch(
          routes: [
            GoRoute(path: '/home', builder: (_, _) => const _HomeRoute()),
          ],
        ),
        StatefulShellBranch(
          routes: [
            GoRoute(
              path: '/import',
              builder: (_, _) => const ImportVideoScreen(),
            ),
          ],
        ),
        StatefulShellBranch(
          routes: [
            GoRoute(path: '/review', builder: (_, _) => const _ReviewRoute()),
          ],
        ),
        StatefulShellBranch(
          routes: [
            GoRoute(
              path: '/export',
              builder: (_, state) {
                final team = state.uri.queryParameters['team'];
                return ExportScreen(key: ValueKey(team), team: team != null);
              },
            ),
          ],
        ),
        if (InheritedWorkspace.current != null)
          StatefulShellBranch(
            routes: [
              GoRoute(
                path: '/highlights',
                builder: (_, _) => const _HighlightsRoute(),
              ),
            ],
          ),
      ],
    ),
  ],
);

class _HighlightsRoute extends ConsumerStatefulWidget {
  const _HighlightsRoute();
  @override
  ConsumerState<_HighlightsRoute> createState() => _HighlightsRouteState();
}

class _HighlightsRouteState extends ConsumerState<_HighlightsRoute> {
  bool choosing = false;

  Future<void> _exportTeam() async {
    if (choosing) return;
    choosing = true;
    try {
      final root = ref.read(projectSessionProvider).projectRoot;
      final video = ref.read(projectProvider).video?['id'];
      bool current() =>
          mounted &&
          TickerMode.valuesOf(context).enabled &&
          root == ref.read(projectSessionProvider).projectRoot &&
          video == ref.read(projectProvider).video?['id'];
      final notifier = ref.read(projectProvider.notifier);
      await notifier.flushReviewQueue();
      if (!current()) return;
      final picker = ref.read(exportOutputPickerProvider);
      final path = await ref.read(playbackCoordinatorProvider).withNativeDialog(
        () async {
          if (!current()) return null;
          return picker.directory(confirmLabel: '按球员分别导出');
        },
      );
      if (!mounted || !current() || path == null) return;
      final state = ref.read(projectProvider);
      if (state.exportRunning || state.exportStartUnconfirmed) {
        context.go('/export');
        return;
      }
      if (state.busy || state.hydrating || state.analysisRunning) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(const SnackBar(content: Text('项目仍在加载，请稍后再导出')));
        return;
      }
      context.go('/export?team=${DateTime.now().microsecondsSinceEpoch}');
      await notifier.export(
        'merge_by_player',
        encoding: ExportScreen.teamEncoding,
        outputDir: path,
        playerIds: [for (final player in state.players) player['id'] as String],
        includeUnassigned: false,
      );
    } catch (error) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('全队导出失败：$error')));
      }
    } finally {
      choosing = false;
    }
  }

  @override
  Widget build(BuildContext context) =>
      InheritedHighlightsScreen(onExport: _exportTeam);
}

/// Home 路由壳:首次进入自动加载最近项目,随后渲染 HomeScreen。
class _HomeRoute extends ConsumerStatefulWidget {
  const _HomeRoute();

  @override
  ConsumerState<_HomeRoute> createState() => _HomeRouteState();
}

class _HomeRouteState extends ConsumerState<_HomeRoute> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) async {
      if (!mounted) return;
      final notifier = ref.read(projectProvider.notifier);
      final target = InheritedWorkspace.takeInitialProject();
      if (target != null && await notifier.openProject(target)) {
        _onProjectOpened();
      }
      if (mounted) await notifier.loadRecentProjects();
    });
  }

  void _onProjectOpened() {
    if (!mounted) return;
    final state = ref.read(projectProvider);
    context.go(
      state.videoPath == null || state.videoPath!.isEmpty
          ? '/import'
          : '/review',
    );
  }

  @override
  Widget build(BuildContext context) =>
      HomeScreen(onProjectOpened: _onProjectOpened);
}

/// Review 路由壳:直接渲染 ReviewScreen(ConsumerStatefulWidget 自行 watch provider)。
class _ReviewRoute extends ConsumerWidget {
  const _ReviewRoute();

  @override
  Widget build(BuildContext context, WidgetRef ref) => const ReviewScreen();
}
