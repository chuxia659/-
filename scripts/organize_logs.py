#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按日期整理 Tiemu 项目的 .clog 日志：
- 将项目根目录中的 *.clog 移动到 logs/archive/YYYY-MM-DD/ 子目录。
- 可选压缩为 ZIP（默认不压缩）。
- 幂等：重复运行不会抛错，目标存在则跳过。
"""
import os
import re
import shutil
import zipfile
import argparse
import time
from typing import List, Dict

NAME_PATTERN = re.compile(r"^simulation-(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})\.clog$")


def project_root() -> str:
    # scripts/organize_logs.py -> 项目根目录是上一层
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def find_clog_files(root: str) -> List[str]:
    files = []
    for name in os.listdir(root):
        if name.endswith(".clog"):
            files.append(os.path.join(root, name))
    return sorted(files)


def get_day_for_file(path: str) -> str:
    base = os.path.basename(path)
    m = NAME_PATTERN.match(base)
    if m:
        return m.group(1)  # YYYY-MM-DD
    # 兜底：按修改时间分组
    ts = os.path.getmtime(path)
    return time.strftime('%Y-%m-%d', time.localtime(ts))


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def move_files_by_day(files: List[str], root: str, dry_run: bool = False) -> Dict[str, List[str]]:
    by_day: Dict[str, List[str]] = {}
    for f in files:
        day = get_day_for_file(f)
        by_day.setdefault(day, []).append(f)
    moved: Dict[str, List[str]] = {day: [] for day in by_day.keys()}
    for day, paths in by_day.items():
        day_dir = os.path.join(root, 'logs', 'archive', day)
        ensure_dir(day_dir)
        for src in paths:
            dest = os.path.join(day_dir, os.path.basename(src))
            if os.path.exists(dest):
                # 已存在则跳过，保证幂等
                moved[day].append(dest)
                continue
            if dry_run:
                moved[day].append(dest)
            else:
                shutil.move(src, dest)
                moved[day].append(dest)
    return moved


def zip_day_folder(root: str, day: str, remove_after_zip: bool = False):
    day_dir = os.path.join(root, 'logs', 'archive', day)
    zip_path = os.path.join(root, 'logs', 'archive', f'{day}.zip')
    # 若 zip 已存在，跳过压缩
    if os.path.exists(zip_path):
        return zip_path
    # 收集需要压缩的文件
    if not os.path.isdir(day_dir):
        return None
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for name in os.listdir(day_dir):
            src = os.path.join(day_dir, name)
            if os.path.isfile(src):
                zf.write(src, arcname=name)
    if remove_after_zip:
        # 删除已压缩的源文件（可选）
        for name in os.listdir(day_dir):
            src = os.path.join(day_dir, name)
            try:
                if os.path.isfile(src):
                    os.remove(src)
            except Exception:
                pass
    return zip_path


def summarize(moved: Dict[str, List[str]]):
    days = sorted(moved.keys())
    print(f"归档天数: {len(days)}")
    for day in days:
        files = moved.get(day) or []
        print(f"- {day}: {len(files)} 条")
        for dest in files[:5]:  # 预览前5条
            print(f"  • {os.path.basename(dest)}")
        if len(files) > 5:
            print(f"  … 以及 {len(files) - 5} 条")


def main():
    parser = argparse.ArgumentParser(description="按日期整理 .clog 日志")
    parser.add_argument('--dry-run', action='store_true', help='仅展示将要移动的目标，不实际移动')
    parser.add_argument('--compress', action='store_true', help='将每日日志打包为 ZIP（不删除原文件）')
    parser.add_argument('--remove-after-zip', action='store_true', help='压缩后删除源 .clog 文件（谨慎使用）')
    args = parser.parse_args()

    root = project_root()
    clog_files = find_clog_files(root)
    if not clog_files:
        print("未发现 .clog 日志文件，无需整理。")
        return
    print(f"发现 {len(clog_files)} 个 .clog 日志文件，开始整理……")
    moved = move_files_by_day(clog_files, root, dry_run=args.dry_run)
    summarize(moved)

    if args.compress:
        print("开始压缩每日日志到 ZIP……")
        for day in sorted(moved.keys()):
            z = zip_day_folder(root, day, remove_after_zip=args.remove_after_zip)
            if z:
                print(f"- {day}: {os.path.basename(z)}")
        print("压缩完成。")

    print("日志整理完成。")


if __name__ == '__main__':
    main()