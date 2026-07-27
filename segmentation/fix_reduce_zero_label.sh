#!/bin/bash
# ============================================================
# fix_reduce_zero_label.sh
# 修复 mmseg 1.2.2 loading.py 中所有 results dict 的 KeyError
# ============================================================
set -euo pipefail

TARGET="/home/carve/miniconda3/envs/vmamba/lib/python3.10/site-packages/mmseg/datasets/transforms/loading.py"

if [ ! -f "$TARGET" ]; then
    echo "ERROR: $TARGET not found, searching..."
    TARGET=$(python3 -c "import mmseg.datasets.transforms.loading; print(mmseg.datasets.transforms.loading.__file__)" 2>/dev/null || echo "")
    if [ -z "$TARGET" ]; then
        echo "FATAL: Cannot locate loading.py"
        exit 1
    fi
    echo "Found: $TARGET"
fi

BACKUP="${TARGET}.bak_$(date +%Y%m%d_%H%M%S)"
cp "$TARGET" "$BACKUP"
echo "Backup: $BACKUP"

# --- 显示需要修补的行 ---
echo ""
echo "=== Lines to patch ==="
grep -n "results\['reduce_zero_label'\]" "$TARGET" || echo "(reduce_zero_label: already ok)"
grep -n "results\['seg_fields'\].append" "$TARGET" || echo "(seg_fields: already ok)"

# --- 修补 1: results['reduce_zero_label'] → results.get('reduce_zero_label', False) ---
sed -i "s/results\['reduce_zero_label'\]/results.get('reduce_zero_label', False)/g" "$TARGET"

# --- 修补 2: results['seg_fields'].append(x) → results.setdefault('seg_fields',[]).append(x) ---
sed -i "s/results\['seg_fields'\].append(\(.*\))/results.setdefault('seg_fields', []).append(\1)/g" "$TARGET"

# --- 验证 ---
echo ""
echo "=== After patching ==="
if grep -q "results\['reduce_zero_label'\]" "$TARGET"; then
    echo "WARNING: reduce_zero_label bracket access still present!"
    grep -n "results\['reduce_zero_label'\]" "$TARGET"
else
    echo "reduce_zero_label: fixed"
fi

if grep -q "results\['seg_fields'\]" "$TARGET"; then
    echo "WARNING: seg_fields bracket access still present!"
    grep -n "results\['seg_fields'\]" "$TARGET"
else
    echo "seg_fields: fixed"
fi

echo ""
echo "Backup: $BACKUP"
echo "Restore: cp $BACKUP $TARGET"
