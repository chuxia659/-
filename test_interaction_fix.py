#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试交互逻辑修复的脚本，验证卡厄斯兰那不再无条件毁灭相同命途的实体。
"""

import sys
sys.path.append('.')

from entities import Pathstrider
from interaction_handler import InteractionHandler
import numpy as np
from constants import PATH_NAMES

print("\n===== 开始测试交互逻辑修复 =====")

# 创建测试实体
print("创建测试实体...")

# 创建转生者（卡厄斯兰那）
reincarnator = Pathstrider("卡厄斯兰那")
reincarnator.trait = "Reincarnator"
reincarnator.titan_affinities = np.zeros(len(PATH_NAMES))
destruction_idx = PATH_NAMES.index("毁灭") if "毁灭" in PATH_NAMES else 0
reincarnator.titan_affinities[destruction_idx] = 10.0  # 毁灭命途占主导
reincarnator.score = 5.0

# 创建相同命途的普通实体
entity_same_path = Pathstrider("TestEntity-SamePath")
entity_same_path.titan_affinities = np.zeros(len(PATH_NAMES))
entity_same_path.titan_affinities[destruction_idx] = 5.0  # 相同命途
entity_same_path.score = 3.0

# 创建不同命途的实体
entity_diff_path = Pathstrider("TestEntity-DiffPath")
entity_diff_path.titan_affinities = np.zeros(len(PATH_NAMES))
diff_path_idx = (destruction_idx + 1) % len(PATH_NAMES)
entity_diff_path.titan_affinities[diff_path_idx] = 5.0  # 不同命途
entity_diff_path.score = 3.0

# 初始化交互处理器
interaction_handler = InteractionHandler()

print("\n===== 测试1: 转生者与相同命途实体交互 =====")
print(f"转生者: {reincarnator.name}, 命途: {PATH_NAMES[destruction_idx]}")
print(f"实体: {entity_same_path.name}, 命途: {PATH_NAMES[destruction_idx]}")

# 模拟交互
culled = interaction_handler.entity_interaction(
    reincarnator, entity_same_path, [], reincarnator, np.zeros(len(PATH_NAMES)), np.zeros(len(PATH_NAMES)), 1.0
)

if culled is entity_same_path:
    print("❌ 测试失败: 实体仍被无条件毁灭")
else:
    print("✅ 测试成功: 相同命途实体没有被无条件毁灭")
    print(f"  - 交互结果: {'无实体被淘汰' if culled is None else f'{culled.name}被淘汰'}")

print("\n===== 测试2: 转生者与不同命途实体交互 =====")
print(f"转生者: {reincarnator.name}, 命途: {PATH_NAMES[destruction_idx]}")
print(f"实体: {entity_diff_path.name}, 命途: {PATH_NAMES[diff_path_idx]}")

# 模拟交互
culled = interaction_handler.entity_interaction(
    reincarnator, entity_diff_path, [], reincarnator, np.zeros(len(PATH_NAMES)), np.zeros(len(PATH_NAMES)), 1.0
)

print(f"  - 交互结果: {'无实体被淘汰' if culled is None else f'{culled.name}被淘汰'}")

print("\n===== 测试完成 =====")