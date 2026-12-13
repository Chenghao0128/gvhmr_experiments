#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GV="$HOME/chenhao_hhi/envs/gvhmr/bin/python"
OUT="$HOME/chenhao_hhi/work/P01_transfer_v01"
export PYTHONIOENCODING=utf-8
"$GV" "$TASK_DIR/p01_transfer_render.py" selftest
"$GV" - "$TASK_DIR" "$OUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
source,root=map(Path,sys.argv[1:])
ready=json.loads((root/'prepare_complete.json').read_text(encoding='utf-8'))
dest=root/'identity_plans';dest.mkdir(exist_ok=True)
for case,meta in ready['cases'].items():
    data=(source/(case+'.json')).read_bytes()
    plan=json.loads(data)
    assert plan['case']==case and plan['identity_audit_passed'] is True
    assert plan['source_cache_sha256']==meta['cache_sha256']
    assert plan['source_video_sha256']==meta['video_sha256']
    path=dest/(case+'.json')
    if path.exists():
        assert path.read_bytes()==data, f'Existing plan differs; not overwritten: {path}'
    else:
        with path.open('xb') as f:f.write(data)
    print('REVIEWED_PLAN_INSTALLED',case,hashlib.sha256(data).hexdigest(),flush=True)
PY
"$GV" "$TASK_DIR/p01_transfer_render.py" run --group control --out "$OUT"
"$GV" "$TASK_DIR/p01_transfer_render.py" run --group verified_link --out "$OUT"
"$GV" "$TASK_DIR/collect_delivery.py" --out "$OUT"
