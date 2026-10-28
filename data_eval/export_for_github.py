"""
M1 데이터·평가 - GitHub에 올릴 파일만 복사 (export_for_github.py)

.gitignore에 걸리지 않는 파일(코드·설정 파일 38개 정도)만 골라 팀 레포 폴더로 복사한다.
frames(2GB), labels.csv, 예측 결과처럼 올리면 안 되는 파일은 복사하지 않는다.

사용법 (m1_데이터평가 폴더에서):
    python export_for_github.py --to "<팀 레포 폴더>\\data_eval"            # 복사
    python export_for_github.py --to "<팀 레포 폴더>\\data_eval" --dry-run  # 목록만 보기
"""
import argparse, fnmatch, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def load_patterns(path):
    pats = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                pats.append(line)
    return pats


def ignored(rel, is_dir, pats):
    rel = rel.replace(os.sep, "/")
    name = rel.rsplit("/", 1)[-1]
    for p in pats:
        dir_only = p.endswith("/")
        q = p.rstrip("/")
        if dir_only and not is_dir:
            continue
        if "/" in q:                       # 경로가 들어 있는 규칙: 폴더 기준 전체 경로와 비교
            if fnmatch.fnmatch(rel, q):
                return True
        elif fnmatch.fnmatch(name, q):     # 이름만 있는 규칙: 어느 폴더에서든
            return True
    return False


def collect(root, pats):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        reld = os.path.relpath(dirpath, root)
        reld = "" if reld == "." else reld
        dirnames[:] = [d for d in dirnames
                       if d != ".git" and not ignored(os.path.join(reld, d), True, pats)]
        for fn in filenames:
            rel = os.path.join(reld, fn)
            if not ignored(rel, False, pats):
                out.append(rel)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", required=True, help="복사할 팀 레포 안의 폴더 (예: <레포>\\data_eval)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pats = load_patterns(os.path.join(HERE, ".gitignore"))
    files = collect(HERE, pats)
    size = sum(os.path.getsize(os.path.join(HERE, f)) for f in files)
    for f in files:
        print(("  " if args.dry_run else "  복사: ") + f.replace(os.sep, "/"))
        if not args.dry_run:
            dst = os.path.join(args.to, f)
            os.makedirs(os.path.dirname(dst) or args.to, exist_ok=True)
            shutil.copy2(os.path.join(HERE, f), dst)
    print(f"\n파일 {len(files)}개, {size / 1024:.0f}KB" + (" (목록만 표시)" if args.dry_run else f" → {args.to}"))


if __name__ == "__main__":
    main()
