"""核对冻结目录记录的文件，用户结果目录不在冻结清单内。"""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[1]
count=0
for line in (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
    expected,name=line.split("  ",1)
    path=(ROOT/name).resolve()
    if not path.is_relative_to(ROOT):raise ValueError("非法冻结路径")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit("FAIL: "+name)
    count+=1
print("PASS:",count,"frozen files")
