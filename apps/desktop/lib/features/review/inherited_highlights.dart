import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:lucide_icons_flutter/lucide_icons.dart';

import '../../components/cs_button.dart';
import '../../providers/project_state.dart';
import '../../theme/app_colors.dart';
import '../experimental/auto_game_media.dart';
import '../experimental/auto_game_source.dart';
import '../export/portrait_trial_dialog.dart';
import 'review_shortcuts.dart';

typedef _Row = Map<String, dynamic>;

List<SourceCut> inheritedCuts(
  List<Map<String, dynamic>> shots,
  Map<String, dynamic> video,
) {
  final duration = video['duration_ms'];
  final raw = <SourceCut>[];
  for (final shot in shots) {
    final start = shot['review_start_ms'] ?? shot['default_start_ms'];
    final end = shot['review_end_ms'] ?? shot['default_end_ms'];
    if (start is! int ||
        end is! int ||
        (duration is int && end > duration) ||
        (shot['video_id'] != null && shot['video_id'] != video['id'])) {
      throw const FormatException('片段与原片不匹配，请在审核页检查剪点。');
    }
    raw.add((start: start, end: end));
  }
  raw.sort((a, b) => a.start.compareTo(b.start));
  final cuts = <SourceCut>[];
  for (final cut in raw) {
    addSourceCut(cuts, cut);
  }
  return cuts;
}

class InheritedHighlightsScreen extends ConsumerStatefulWidget {
  const InheritedHighlightsScreen({super.key, required this.onExport});
  final VoidCallback onExport;
  @override
  ConsumerState<InheritedHighlightsScreen> createState() => _HighlightsState();
}

class _HighlightsState extends ConsumerState<InheritedHighlightsScreen> {
  int _request = 0;

  Future<void> _play(ProjectState state, String id, List<_Row> shots) async {
    final request = ++_request;
    bool current() =>
        request == _request &&
        TickerMode.valuesOf(context).enabled &&
        ModalRoute.of(context)?.isCurrent != false &&
        ref.read(projectProvider).video?['id'] == state.video?['id'];
    try {
      if (state.multiVideo) {
        final session = ref.read(projectSessionProvider).snapshot();
        await ref.read(projectProvider.notifier).flushReviewQueue();
        if (!mounted ||
            !current() ||
            ref.read(projectSessionProvider).projectRoot !=
                session.projectRoot) {
          return;
        }
        await showDialog<void>(
          context: context,
          builder: (_) => PortraitTrialDialog(
            engine: session.engine,
            projectRoot: session.projectRoot,
            playerIds: [id],
            includeUnassigned: false,
            previewFraming: 'original',
          ),
        );
        return;
      }
      final path = state.videoPath;
      final video = state.video;
      if (path == null ||
          path.isEmpty ||
          video == null ||
          video['source_path'] != path) {
        throw const FormatException('找不到原片，请在导入页检查视频位置。');
      }
      final cuts = inheritedCuts(shots, video);
      final file = await playbackFile(path);
      if (!mounted || !current()) return;
      final modified = video['source_mtime_ns'];
      if (file == null ||
          file.size != video['source_size_bytes'] ||
          modified is! int ||
          (modified ~/ 1000000 - file.modified).abs() > 1) {
        throw const FormatException('原片缺失或已更改，请在导入页核对视频。');
      }
      await showDialog<void>(
        context: context,
        builder: (_) => PlayWindow(
          path: path,
          start: cuts.first.start,
          cuts: cuts,
          stamp: (file.size, file.modified),
          sourceId: file.sourceId,
        ),
      );
    } catch (error) {
      if (mounted && current()) {
        ScaffoldMessenger.of(context)
          ..hideCurrentSnackBar()
          ..showSnackBar(
            SnackBar(
              content: Text(
                error is FormatException ? error.message : '无法播放集锦：$error',
              ),
            ),
          );
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final state = ref.watch(projectProvider);
    final colors = AppColors.of(context);
    final groups = <String, List<_Row>>{};
    for (final shot in state.candidates) {
      final id = shot['player_id']?.toString();
      if (id == null ||
          id.isEmpty ||
          shot['selection_status'] == 'excluded' ||
          shot['review_status'] == 'excluded') {
        continue;
      }
      (groups[id] ??= []).add(shot);
    }
    final rows = [
      for (final (index, player) in state.players.indexed)
        if (groups[player['id']?.toString()] case final shots?)
          (
            slot: index + 1,
            id: player['id'].toString(),
            name: player['name']?.toString() ?? '未命名',
            shots: shots,
          ),
    ];
    final total = rows.fold<int>(0, (n, row) => n + row.shots.length);
    return Padding(
      padding: const EdgeInsets.all(24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  '个人集锦',
                  style: TextStyle(
                    fontSize: 22,
                    fontWeight: FontWeight.bold,
                    color: colors.textPrimary,
                  ),
                ),
              ),
              CsButton(
                icon: LucideIcons.download,
                label: const Text('全队导出'),
                onPressed: rows.isEmpty || state.hydrating
                    ? null
                    : () {
                        _request++;
                        widget.onExport();
                      },
              ),
            ],
          ),
          const SizedBox(height: 12),
          if (state.hydrating)
            const LinearProgressIndicator()
          else if (rows.isEmpty)
            Expanded(
              child: Center(
                child: Text(
                  state.hydrateError ?? '在审核页给保留的进球标上球员，就能在这里连播。',
                  style: TextStyle(color: colors.textSecondary),
                ),
              ),
            )
          else ...[
            Text(
              '${rows.length} 人 · $total 球    点击球员名字${state.multiVideo ? "预览多段集锦" : "直接连播"}',
              style: TextStyle(color: colors.textSecondary),
            ),
            const SizedBox(height: 16),
            Expanded(
              child: ListView.separated(
                itemCount: rows.length,
                separatorBuilder: (_, _) => const SizedBox(height: 8),
                itemBuilder: (context, i) {
                  final row = rows[i];
                  final color = colors.player(row.slot - 1);
                  return Material(
                    color: colors.surface,
                    borderRadius: BorderRadius.circular(10),
                    clipBehavior: Clip.antiAlias,
                    child: ListTile(
                      key: ValueKey('highlights-${row.id}'),
                      onTap: () => _play(state, row.id, row.shots),
                      leading: CircleAvatar(
                        radius: 17,
                        backgroundColor: color.withValues(alpha: .12),
                        child: Text(
                          row.slot < reviewPlayerKeys.length
                              ? keyCapLabel(reviewPlayerKeys[row.slot].$1)
                              : '${row.slot}',
                          style: TextStyle(color: color),
                        ),
                      ),
                      title: Text(
                        row.name,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          color: colors.textPrimary,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      trailing: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text(
                            '${row.shots.length} 球',
                            style: TextStyle(color: colors.textSecondary),
                          ),
                          const SizedBox(width: 16),
                          Icon(
                            LucideIcons.play,
                            color: colors.orange,
                            size: 18,
                          ),
                        ],
                      ),
                    ),
                  );
                },
              ),
            ),
          ],
        ],
      ),
    );
  }
}
