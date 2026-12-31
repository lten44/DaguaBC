"""Local source review archive. Never upload automatically."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
root = Path(__file__).resolve().parents[1]
files=set()
for glob in [
    'VERSION','docs/WINDOWS_DISTRIBUTION.md','LICENSE','NOTICE','docs/RC1_BUILD.md','CHANGELOG.md','LICENSES/*.txt','docs/architecture/SQLITE_SCHEMA_V1.sql',
    'docs/MODEL_AND_DATA_LICENSES.md','docs/RC1_LOCAL_MODELS.md','docs/THIRD_PARTY_NOTICES.md',
    'apps/desktop/lib/**/*.dart','apps/desktop/pubspec.*','apps/desktop/assets/**/*',
    'apps/desktop/windows/runner/**/*','apps/desktop/windows/CMakeLists.txt','apps/desktop/windows/flutter/CMakeLists.txt',
    'packages/bhe_*/lib/**/*','packages/bhe_*/pubspec.*','packages/bhe_*/l10n.yaml',
    'engine/python/basketball_engine/**/*.py','src/basketball_highlight/**/*.py',
    'p2/auto_roi_capture.py','p2/camera_displacement.py','p2/hoop_candidates.py','p2/hoop_timeline.py','p3/event_ledger.py',
    'scripts/auto_game.py','scripts/rc1*.py','scripts/rc1.iss','scripts/build_rc1.ps1','scripts/inherit_projects.py',
    '.tooling/auto-game/runtime/scripts/*.py','.tooling/auto-game/runtime/src/**/*.py',
    '.tooling/auto-game/runtime/docs/architecture/SQLITE_SCHEMA_V1.sql',
]:
    for p in root.glob(glob):
        if not p.is_file(): continue
        if p.resolve()!=p or p.suffix.lower() not in {'','.dart','.py','.txt','.cmd','.ps1','.yaml','.md','.lock','.json','.arb','.otf','.ico','.cpp','.h','.rc','.manifest','.sql','.png','.iss'}:
            raise ValueError(p)
        files.add(p)
rt=root/'.tooling/auto-game/runtime/python/Lib/site-packages'
out=root/'dist/source100'
out.mkdir(exist_ok=True)
archive=out/'DaguaBC-1.0.0-Windows-Source.zip'
with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
    for p in sorted(files):
        z.write(p,p.relative_to(root).as_posix())
    z.writestr('runtime-distributions.txt','\n'.join(sorted(d.name for d in rt.glob('*.dist-info'))))
with ZipFile(archive) as z:
    assert z.testzip() is None
    print(len(z.namelist()),archive.stat().st_size,hashlib.sha256(archive.read_bytes()).hexdigest())

