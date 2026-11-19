#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/repo || exit 1
if [ ! -d .git ]; then
  git init -q
fi
cat > .gitignore <<'EOF'
__pycache__/
*.pyc
*.o
*.so
.pytest_cache/
EOF
git add -A
git -c user.name="GGQO" -c user.email="ggqo@localhost" \
    commit -q -m "初始提交：阶段 1-6 代码、文档与结果" || echo "nothing to commit"
git log --oneline -1
echo "== status =="
git status --short | head -5
echo "== size =="
du -sh . .git 2>/dev/null
