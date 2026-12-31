part of 'auto_game_studio.dart';

/// One bounded request per visited page. An unseen page never adds a name.
class _CompareKits extends StatefulWidget {
  const _CompareKits({
    required this.items,
    required this.label,
    required this.load,
    required this.replay,
  });
  final List<Json> items;
  final String label;
  final Future<List<Json>> Function(List<String>) load;
  final Future<void> Function(Json) replay;

  @override
  State<_CompareKits> createState() => _CompareKitsState();
}

class _CompareKitsState extends State<_CompareKits> {
  static const pageSize = 3;
  final visited = <String>{};
  final selected = <String>{};
  int index = 0;
  bool waiting = true;
  String failure = '';
  Map<String, Uint8List> photos = {};
  List<Json> get page => widget.items.skip(index).take(pageSize).toList();

  @override
  void initState() {
    super.initState();
    unawaited(load(0));
  }

  Future<void> load(int start) async {
    setState(() {
      index = start;
      waiting = true;
      failure = '';
      photos = {};
    });
    try {
      final ids = [for (final e in page) e.str('id')];
      final response = await widget.load(ids);
      if (!mounted) return;
      final data = <String, Uint8List>{};
      if (response.length != ids.length) throw const FormatException();
      for (var i = 0; i < ids.length; i++) {
        final row = response[i];
        if (row['id'] != ids[i]) throw const FormatException();
        if (row.str('jpeg').isNotEmpty) {
          data[ids[i]] = base64Decode(row.str('jpeg'));
        }
      }
      photos = data;
      for (final e in page) {
        final id = e.str('id');
        if (visited.add(id) &&
            photos.containsKey(id) &&
            e['result'] == 'likely' &&
            const {
              'same_track',
              'multi_frame',
              'kit_print',
            }.contains(e['identity']) &&
            !e.yes('printConflict')) {
          selected.add(id);
        }
      }
    } on LocalFailure catch (e) {
      failure = e.message;
    } on Object {
      failure = '无法读取这页衣着，请回放核对后再选择。';
    } finally {
      if (mounted) setState(() => waiting = false);
    }
  }

  Widget row(Json e) {
    final id = e.str('id'), image = photos[id];
    return Row(
      children: [
        Checkbox(
          key: ValueKey('name-event-$id'),
          value: selected.contains(id),
          onChanged: (v) => setState(() {
            visited.add(id);
            if (v == true) {
              selected.add(id);
            } else {
              selected.remove(id);
            }
          }),
        ),
        SizedBox(
          width: 76,
          height: 88,
          child: image == null
              ? const Icon(Icons.image_not_supported_outlined, color: _sub)
              : Image.memory(
                  image,
                  fit: BoxFit.contain,
                  excludeFromSemantics: true,
                ),
        ),
        _gap,
        Expanded(
          child: ListTile(
            contentPadding: EdgeInsets.zero,
            title: Text(clipTime(e.integer('ms'))),
            subtitle: Text(
              image == null
                  ? '衣着不清，请回放'
                  : _identityNotes[e['identity']] ?? '待核实',
              style: _small,
            ),
            trailing: const Icon(Icons.play_circle_outline, color: _orange),
            onTap: () => widget.replay(e),
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final total = widget.items.length;
    return PopScope(
      canPop: !waiting,
      child: AlertDialog(
        title: Text(
          '核对出手者 · ${widget.label}',
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
        ),
        content: SizedBox(
          width: 470,
          height: math.min(620.0, 118.0 + page.length * 96.0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                '对照出手附近的衣着。点播放看原片，取消勾选可疑片段。只填空白姓名，保留状态不变。',
                style: _small,
              ),
              _gap,
              if (failure.isNotEmpty)
                Text(failure, style: _small.copyWith(color: _orange)),
              Expanded(
                child: waiting
                    ? const Center(child: CircularProgressIndicator())
                    : ListView.separated(
                        key: ValueKey('kit-page-$index'),
                        itemCount: page.length,
                        itemBuilder: (_, i) => row(page[i]),
                        separatorBuilder: (_, _) => const Divider(height: 6),
                      ),
              ),
              if (total > pageSize)
                Row(
                  children: [
                    IconButton(
                      tooltip: '上一页',
                      icon: const Icon(Icons.chevron_left),
                      onPressed: waiting || index == 0
                          ? null
                          : () => load(index - pageSize),
                    ),
                    Text('${index + 1}–${index + page.length} / $total'),
                    IconButton(
                      tooltip: '下一页',
                      icon: const Icon(Icons.chevron_right),
                      onPressed: waiting || index + pageSize >= total
                          ? null
                          : () => load(index + pageSize),
                    ),
                    const Spacer(),
                    Text('只勾选看过的页', style: _small),
                  ],
                ),
            ],
          ),
        ),
        actions: [
          Text('已选 ${selected.length} / $total 段', style: _small),
          TextButton(
            onPressed: waiting ? null : () => Navigator.pop(context),
            child: const Text('返回'),
          ),
          FilledButton(
            onPressed: waiting || selected.isEmpty
                ? null
                : () => Navigator.pop(context, selected.toList()),
            child: const Text('确认命名'),
          ),
        ],
      ),
    );
  }
}
