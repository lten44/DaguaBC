part of 'auto_game_studio.dart';

typedef _ShotSelection = ({String name, List<String> events});

// Start with the largest direct comparison backed by a visible group.
// The reference is a display choice. No shot is ticked on opening.
Json? openingShotReference(List<Json> items) {
  final visible = {for (final p in items) p.str('id')};
  final groups = <String, Set<String>>{};
  for (final p in items) {
    final group = p.sub('event').str('group');
    if (group.isNotEmpty) {
      (groups[group] ??= <String>{}).add(p.str('id'));
    }
  }
  Json? choice;
  var best = 2;
  for (final p in items) {
    final members = groups[p.sub('event').str('group')];
    if (members == null || members.length < 2) continue;
    final count =
        members.length +
        (p['similar'] as List? ?? const [])
            .cast<String>()
            .where((id) => visible.contains(id) && !members.contains(id))
            .toSet()
            .length;
    if (count > members.length && count > best) {
      choice = p;
      best = count;
    }
  }
  if (choice != null) return choice;
  for (final p in items) {
    final peers = (p['kitPeers'] as List? ?? const []).cast<String>().toSet();
    if (!peers.contains(p.str('id')) &&
        visible.containsAll(peers) &&
        peers.length + 1 > best) {
      choice = p;
      best = peers.length + 1;
    }
  }
  return choice;
}

// The gallery is a permutation only. Selections, playback and edits always
// use the original timeline. Never chain A~B and B~C into an A~C link.
List<Json> orderShotCards(List<Json> items, String anchor) {
  final ref = items.singleWhere((p) => p['id'] == anchor);
  final group = ref.sub('event').str('group');
  final byId = {for (final p in items) p.str('id'): p};
  final ids = <String>{
    anchor,
    if (group.isNotEmpty)
      for (final p in items)
        if (p.sub('event')['group'] == group) p.str('id'),
    for (final key in (ref['similar'] as List? ?? const []).cast<String>())
      if (byId.containsKey(key)) key,
    for (final key in (ref['kitPeers'] as List? ?? const []).cast<String>())
      if (byId.containsKey(key)) key,
    ...byId.keys,
  };
  return [for (final key in ids) byId[key]!];
}

extension _PlayerPhotos on _State {
  List<Json> cardsFor(String name) {
    final available = <String, Json>{
      for (final e in events)
        if (e.str('name') == name) e.str('id'): e,
    };
    return [
      for (final p in game.rows('playerCards'))
        if (available.containsKey(p.str('id')))
          {...p, 'event': available[p.str('id')]},
    ];
  }

  Future<void> playCards(List<Json> items) async {
    final cuts = <SourceCut>[];
    for (final card in items) {
      addSourceCut(cuts, (
        start: card.integer('start'),
        end: card.integer('end'),
      ));
    }
    if (cuts.isNotEmpty) await showReel(cuts);
  }

  Future<void> compareShots(List<Json> items) async {
    final snapshot = game.identity;
    final chosen = await showDialog<_ShotSelection>(
      context: context,
      barrierDismissible: false,
      builder: (_) => _ShotSheet(
        items: items,
        names: names,
        groupTitle: groupTitle,
        load: (ids) async => (await ask('shot_cards', {
          ...snapshot,
          'events': ids,
        })).rows('cards'),
        play: playCards,
      ),
    );
    if (!mounted ||
        chosen == null ||
        review == null ||
        game['session'] != snapshot['session'] ||
        game['revision'] != snapshot['revision']) {
      return;
    }
    await edit({
      'type': 'name_shots',
      'events': chosen.events,
      'name': chosen.name,
    }, note: '已给 ${chosen.events.length} 球填入姓名，进球仍待确认。可撤销。');
  }
}

/// Decode only the visible page. Never retain local pictures in the app's global cache.
class _ShotSheet extends StatefulWidget {
  const _ShotSheet({
    required this.items,
    required this.names,
    required this.groupTitle,
    required this.load,
    required this.play,
  });
  final List<Json> items;
  final List<String> names;
  final String Function(String) groupTitle;
  final Future<List<Json>> Function(List<String>) load;
  final Future<void> Function(List<Json>) play;

  @override
  State<_ShotSheet> createState() => _ShotSheetState();
}

class _ShotSheetState extends State<_ShotSheet> {
  static const pageSize = 6;
  final selected = <String>{};
  final name = TextEditingController();
  final images = <String, Map<String, ui.Image>>{};
  int index = 0;
  int originalPage = 0;
  Json? reference;
  late List<Json> display = widget.items;
  bool waiting = false, closing = false;
  String moment = 'at', failure = '';

  List<Json> get page => display.skip(index).take(pageSize).toList();
  List<Json> get chosen =>
      widget.items.where((p) => selected.contains(p.str('id'))).toList();

  @override
  void initState() {
    super.initState();
    reference = openingShotReference(widget.items);
    if (reference != null) {
      display = orderShotCards(widget.items, reference!.str('id'));
    }
    unawaited(load(0));
  }

  void clearImages() {
    for (final frames in images.values) {
      for (final frame in frames.values) {
        frame.dispose();
      }
    }
    images.clear();
  }

  @override
  void dispose() {
    name.dispose();
    clearImages();
    super.dispose();
  }

  Future<void> decode(Json card, Json response) async {
    final id = card.str('id'), t = card.integer('pts');
    if (response['id'] != id || response.sub('at')['pts'] != t) {
      throw const FormatException();
    }
    if (card['kitPts'] != null &&
        (card['kitPts'] is! int ||
            response.sub('kit')['pts'] != card['kitPts'])) {
      throw const FormatException();
    }
    final pictures = <String, ui.Image>{};
    try {
      for (final key in [
        'at',
        'before',
        'after',
        if (card['kitPts'] != null) 'kit',
      ]) {
        if (response[key] == null) continue;
        final p = response.sub(key), stamp = p['pts'];
        if (stamp is! int ||
            key == 'before' && stamp >= t ||
            key == 'after' && stamp <= t) {
          throw const FormatException();
        }
        final codec = await ui.instantiateImageCodec(
          base64Decode(p.str('jpeg')),
        );
        try {
          pictures[key] = (await codec.getNextFrame()).image;
        } finally {
          codec.dispose();
        }
      }
      if (!mounted || closing) return;
      images[id] = pictures;
    } finally {
      if (!identical(images[id], pictures)) {
        for (final picture in pictures.values) {
          picture.dispose();
        }
      }
    }
  }

  Future<void> load(int first) async {
    if (waiting) return;
    clearImages();
    setState(() {
      waiting = true;
      index = first;
      if (moment == 'kit' && !page.any((p) => p['kitPts'] != null)) {
        moment = 'at';
      }
      failure = '';
    });
    try {
      final slice = page;
      // Show the first picture without waiting for all six seeks.
      for (var i = 0; i < slice.length;) {
        final batch = slice.skip(i).take(i == 0 ? 1 : 2).toList();
        final cards = await widget.load([
          for (final item in batch) item.str('id'),
        ]);
        if (!mounted || closing) return;
        if (cards.length != batch.length) throw const FormatException();
        for (var j = 0; j < cards.length; j++) {
          await decode(batch[j], cards[j]);
          if (!mounted || closing) return;
        }
        setState(() {});
        i += batch.length;
      }
    } on LocalFailure catch (e) {
      failure = e.message;
    } on Object {
      failure = '出手原帧核对失败，请重新读取。';
    } finally {
      if (mounted) {
        setState(() {
          waiting = false;
        });
        if (closing) Navigator.pop(context);
      }
    }
  }

  void switchCard(String id) {
    if (!images.containsKey(id) || closing) return;
    setState(() {
      if (!selected.remove(id)) selected.add(id);
    });
  }

  Future<void> arrange(Json? item) async {
    if (waiting || closing) return;
    if (item != null) {
      final position = widget.items.indexWhere((p) => p['id'] == item['id']);
      originalPage = (position ~/ pageSize) * pageSize;
    }
    reference = item;
    display = item == null
        ? widget.items
        : orderShotCards(widget.items, item.str('id'));
    await load(item == null ? originalPage : 0);
  }

  Widget tile(Json item) {
    final event = item.sub('event'), id = item.str('id');
    final image = images[id]?[moment];
    final active = selected.contains(id);
    final group = event.str('group');
    final isRef = reference?['id'] == id;
    final same = group.isNotEmpty && reference?.sub('event')['group'] == group;
    final similar = (reference?['similar'] as List? ?? const []).contains(id);
    final across = (reference?['kitPeers'] as List? ?? const []).contains(id);
    final uncertain = event['identity'] == 'track_disagreement';
    final title = isRef
        ? (uncertain ? '基准 · 轨迹有分歧' : '对照基准')
        : same
        ? '同组建议'
        : similar
        ? (uncertain ? '衣着相似 · 轨迹有分歧' : '衣着相似 · 待核')
        : across
        ? '跨段衣着相似 · 待核'
        : uncertain
        ? '轨迹有分歧 · 待核'
        : group.isEmpty
        ? '未分组'
        : widget.groupTitle(group);
    final comparable =
        (item['similar'] as List? ?? const []).isNotEmpty ||
        (item['kitPeers'] as List? ?? const []).isNotEmpty ||
        group.isNotEmpty &&
            widget.items.any(
              (p) => p['id'] != id && p.sub('event')['group'] == group,
            );
    return Material(
      color: active ? const Color(0xff17352f) : _panel,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(12),
        side: BorderSide(color: active ? _green : _line, width: active ? 2 : 1),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Expanded(
            child: Semantics(
              label: '$title ${clipTime(event.integer('ms'))}',
              checked: active,
              child: InkWell(
                key: ValueKey('shot-$id'),
                onTap: image == null ? null : () => switchCard(id),
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    if (image != null)
                      RawImage(
                        image: image,
                        fit: BoxFit.contain,
                        filterQuality: FilterQuality.medium,
                      )
                    else
                      Center(
                        child: waiting && !images.containsKey(id)
                            ? const SizedBox.square(
                                dimension: 22,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                ),
                              )
                            : Text(
                                moment == 'kit' ? '无独立衣着参照' : '此时刻无原帧',
                                style: _small,
                              ),
                      ),
                    Positioned(
                      top: 8,
                      left: 8,
                      child: DecoratedBox(
                        decoration: BoxDecoration(
                          color: _ink.withValues(alpha: .8),
                          shape: BoxShape.circle,
                        ),
                        child: Icon(
                          active
                              ? Icons.check_circle_rounded
                              : Icons.circle_outlined,
                          color: active ? _green : _text,
                          size: 26,
                        ),
                      ),
                    ),
                    if (comparable || isRef)
                      Positioned(
                        top: 5,
                        right: 5,
                        child: IconButton.filledTonal(
                          key: ValueKey('compare-$id'),
                          tooltip: isRef ? '恢复时间顺序' : '以这球为基准，先看同组和相似衣着',
                          onPressed: !waiting && image != null && !closing
                              ? () => arrange(isRef ? null : item)
                              : null,
                          icon: Icon(
                            isRef ? Icons.schedule : Icons.manage_search,
                            size: 21,
                          ),
                        ),
                      ),
                  ],
                ),
              ),
            ),
          ),
          Row(
            children: [
              _gap,
              Expanded(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      clipTime(event.integer('ms')),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                    Text(
                      item.yes('beforeLoss') ? '失锁前 · $title' : title,
                      style: _small,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ],
                ),
              ),
              IconButton(
                tooltip: '回看这次出手',
                icon: const Icon(
                  Icons.play_circle_outline_rounded,
                  color: _orange,
                ),
                onPressed: images.containsKey(id) && !closing
                    ? () => widget.play([item])
                    : null,
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget gallery() => LayoutBuilder(
    builder: (context, area) {
      final columns = area.maxWidth >= 650
          ? 3
          : area.maxWidth >= 390
          ? 2
          : 1;
      return GridView.builder(
        key: ValueKey('shot-page-$index'),
        itemCount: page.length,
        gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
          crossAxisCount: columns,
          mainAxisSpacing: 10,
          crossAxisSpacing: 10,
          mainAxisExtent: ((area.maxHeight - 10) / 2).clamp(204.0, 325.0),
        ),
        itemBuilder: (_, j) => tile(page[j]),
      );
    },
  );

  @override
  Widget build(BuildContext context) {
    final total = widget.items.length;
    final ready =
        !waiting && failure.isEmpty && selected.isNotEmpty && !closing;
    final target = name.text.trim();
    final earlier = widget.items.any((e) => e.yes('beforeLoss'));
    return PopScope(
      canPop: !waiting,
      child: Dialog(
        insetPadding: const EdgeInsets.all(22),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 880, maxHeight: 830),
          child: Padding(
            padding: _pad,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    const Expanded(child: Text('核对同一位球员', style: _heading)),
                    Text(
                      '${index + 1}–${index + page.length} / $total',
                      style: _small,
                    ),
                    if (total > pageSize) ...[
                      IconButton(
                        tooltip: '上一页出手',
                        onPressed: waiting || index == 0
                            ? null
                            : () => load(index - pageSize),
                        icon: const Icon(Icons.chevron_left),
                      ),
                      IconButton(
                        tooltip: '下一页出手',
                        onPressed: waiting || index + pageSize >= total
                            ? null
                            : () => load(index + pageSize),
                        icon: const Icon(Icons.chevron_right),
                      ),
                    ],
                    IconButton(
                      tooltip: '关闭对照',
                      icon: const Icon(Icons.close_rounded),
                      onPressed: closing
                          ? null
                          : () {
                              if (waiting) {
                                setState(() => closing = true);
                              } else {
                                Navigator.pop(context);
                              }
                            },
                    ),
                  ],
                ),
                Wrap(
                  spacing: 12,
                  runSpacing: 6,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    SegmentedButton<String>(
                      segments: [
                        const ButtonSegment(
                          value: 'before',
                          label: Text('出手前'),
                        ),
                        const ButtonSegment(value: 'at', label: Text('出手时')),
                        const ButtonSegment(value: 'after', label: Text('出手后')),
                        if (page.any((p) => p['kitPts'] != null))
                          const ButtonSegment(
                            value: 'kit',
                            label: Text('衣着参照'),
                          ),
                      ],
                      selected: {moment},
                      showSelectedIcon: false,
                      onSelectionChanged: (v) =>
                          setState(() => moment = v.single),
                    ),
                    if (reference != null)
                      TextButton.icon(
                        key: const ValueKey('restore-shot-order'),
                        icon: const Icon(Icons.schedule, size: 17),
                        onPressed: waiting || closing
                            ? null
                            : () => arrange(null),
                        label: const Text('恢复时间顺序'),
                      ),
                    Text(
                      reference != null
                          ? '按同组、相似衣着排前，请逐球勾选。'
                          : earlier
                          ? '失锁前片段请核对篮筐。只填姓名，不确认进球。'
                          : '点右上角查找同组或相似衣着。勾选只填姓名。',
                      style: _small,
                    ),
                  ],
                ),
                _gap,
                if (failure.isNotEmpty)
                  Row(
                    children: [
                      Expanded(
                        child: Text(
                          failure,
                          style: _small.copyWith(color: _orange),
                        ),
                      ),
                      TextButton(
                        onPressed: () => load(index),
                        child: const Text('重试'),
                      ),
                    ],
                  ),
                Expanded(child: gallery()),
                _gap,
                Row(
                  children: [
                    Expanded(
                      child: TextField(
                        key: const ValueKey('shots-name'),
                        controller: name,
                        maxLength: 32,
                        onChanged: (_) => setState(() {}),
                        decoration: InputDecoration(
                          isDense: true,
                          counterText: '',
                          hintText: '输入球员姓名',
                          suffixIcon: widget.names.isEmpty
                              ? null
                              : PopupMenuButton<String>(
                                  tooltip: '使用已有姓名',
                                  onSelected: (v) =>
                                      setState(() => name.text = v),
                                  itemBuilder: (_) => [
                                    for (final n in widget.names)
                                      PopupMenuItem(value: n, child: Text(n)),
                                  ],
                                ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    TextButton.icon(
                      key: const ValueKey('play-shots'),
                      onPressed: ready ? () => widget.play(chosen) : null,
                      icon: const Icon(Icons.play_circle_outline_rounded),
                      label: Text('连看 ${selected.length} 球'),
                    ),
                    const SizedBox(width: 8),
                    FilledButton(
                      key: const ValueKey('assign-shots'),
                      onPressed: ready && target.isNotEmpty
                          ? () => Navigator.pop(context, (
                              name: target,
                              events: [for (final e in chosen) e.str('id')],
                            ))
                          : null,
                      child: const Text('保存姓名'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
