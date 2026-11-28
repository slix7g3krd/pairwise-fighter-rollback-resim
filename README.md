# pairwise-fighter-rollback-resim

## 领域

游戏、图形与多媒体

## 主题

格斗对战回滚重演与输入定界

## 说明

全量状态快照、动画状态回滚、音频事件去重。

初始状态下 `game/fighter.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
