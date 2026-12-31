part of 'auto_game_studio.dart';

extension _ModelSetup on _State {
  Future<bool> ensureModels({bool manage = false}) async {
    var models = await ask('models');
    if (!mounted) return false;
    refresh(() => personModel = models.yes('person'));
    if (!manage && models.yes('ball')) return true;
    var working = false;
    var message = '';
    final ok = await showDialog<bool>(
      context: context,
      barrierDismissible: false,
      builder: (dialog) => StatefulBuilder(builder: (ctx, update) {
        Future<void> select({bool download = false}) async {
          update(() { working = true; message = download ? '正在从 GitHub 获取并校验篮球模型，请稍候…' : ''; });
          try {
            final file = download ? null : await openFile(acceptedTypeGroups: const [
              XTypeGroup(label: '识别模型', extensions: ['onnx', 'pt', 'exe']),
            ]);
            if ((!download && file == null) || !ctx.mounted) return;
            models = await ask('models', download ? {'downloadBall': true} : {'path': file!.path});
            refresh(() => personModel = models.yes('person'));
            message = '已通过校验并保存，下次可直接使用。';
          } on LocalFailure catch (error) {
            message = error.message;
          } on Object catch (error) {
            message = '读取模型失败，请检查文件权限（${error.runtimeType}）。';
          } finally {
            if (ctx.mounted) update(() => working = false);
          }
        }

        Widget row(String key, String title, String file, String url, String link) {
          final ready = models.yes(key);
          return ListTile(
            contentPadding: EdgeInsets.zero,
            leading: Icon(ready ? Icons.check_circle : Icons.circle_outlined,
                color: ready ? _green : _sub),
            title: Text(title, style: const TextStyle(fontSize: 15)),
            subtitle: Text('${ready ? "已就绪" : "未配置"} · $file', style: _small),
            trailing: key == 'ball' && !ready ? FilledButton(onPressed: working ? null : () => select(download: true), child: const Text('下载篮球模型')) : TextButton(
              onPressed: working ? null : () async {
                try {
                  final result = await Process.run('explorer.exe', [url]);
                  if (ctx.mounted && result.exitCode != 0) {
                    update(() => message = '请在浏览器打开 $url');
                  }
                } on ProcessException {
                  if (ctx.mounted) update(() => message = '请在浏览器打开 $url');
                }
              },
              child: Text(link),
            ),
          );
        }

        return PopScope(
          canPop: !working,
          child: AlertDialog(
            backgroundColor: _panel,
            title: Text(manage ? '管理识别模型' : '先配置篮球模型'),
            content: SizedBox(width: 520, child: SingleChildScrollView(child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('只需篮球模型即可自动找进球、手动分组。请使用有权使用的文件，校验后保存在本机。'),
                const SizedBox(height: 10),
                row('ball', '篮球识别 · 必需', 'bball_model.onnx',
                    'https://github.com/lten44/DaguaBC/releases/tag/v0.3.1', '查看发布页'),
                const Text('从 GitHub 读取约 147 MB，提取模型，不安装旧版。也可选择本地 ONNX 或官方 0.3.1 安装包。', style: _small),
                const Divider(),
                row('person', '人物辅助 · 可选', 'yolox_nano.onnx',
                    'https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0', '官方下载'),
                row('pt', '旧工程跟踪 · 可选', 'bball_model.pt',
                    'https://github.com/fly7632785/basketball-highlight-editor/blob/0472b95072c7cdd4fe3864b1a1288e27ab5ee379/models/bball_model.pt', '上游下载'),
                if (working) const LinearProgressIndicator(),
                if (message.isNotEmpty) SelectableText(message, style: _small),
              ],
            ))),
            actions: [
              TextButton(onPressed: working ? null : () => Navigator.pop(dialog, false),
                  child: Text(manage ? '关闭' : '稍后配置')),
              OutlinedButton(onPressed: working ? null : () => select(), child: const Text('选择本地模型')),
              if (!manage) FilledButton(
                onPressed: !working && models.yes('ball') ? () => Navigator.pop(dialog, true) : null,
                child: const Text('继续识别'),
              ),
            ],
          ),
        );
      }),
    );
    return ok == true;
  }
}
