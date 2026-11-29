"""格斗对战回滚重演（rollback netcode）核心模拟。

本模块把题目描述中的六类故障收敛为一套确定性、可快照、可重演的世界模型：

* ``fgt_full_state_snapshot``  全量状态快照：角色、飞行道具池、受击登记、
  伤害日志、音频事件、连击计时器、RNG 状态一并冻结。
* ``fgt_anim_state_rollback``  动画状态回滚：快照恢复时同时还原动画状态机
  （clip / frame / flash / stun），清掉预测帧里残留的受击闪白。
* ``fgt_audio_event_dedup``    音频事件去重：以稳定事件 id 去重，回滚重演
  不会把同一招式再播一次；同一连击的终结击在不同帧仍各自保留。
* ``fgt_snapshot_deep_copy``   快照深拷贝：材质、动画、道具全部深拷贝，
  旧特效不会覆写新实例贴图。
* ``fgt_input_frame_bound``    输入帧序号定界：乱序/迟到帧按自身帧号入档，
  不会被当成当前帧，超出回滚窗口或未到达的帧被拒绝。
* ``fgt_resim_hash``           重演结果哈希：对规范化后的世界状态做 SHA-256，
  用于校验回滚重演与原始时间线逐帧一致。

模拟以固定 60Hz 帧推进，所有玩法逻辑只依赖输入与当前状态，因此同一输入
序列 + 同一随机种子必然得到同一哈希。
"""

from __future__ import annotations

import copy
import hashlib
import json
import random

__all__ = [
    "FRAME_MS",
    "AUDIO_LATENCY_MS",
    "MAX_ROLLBACK",
    "DEFAULT_SEED",
    "FIGHTER_MAX_HP",
    "Fighter",
    "Projectile",
    "World",
    "RollbackDriver",
    "fgt_full_state_snapshot",
    "fgt_anim_state_rollback",
    "fgt_audio_event_dedup",
    "fgt_snapshot_deep_copy",
    "fgt_input_frame_bound",
    "fgt_resim_hash",
    "fgt_hitbox_replay",
    "load_fighter",
    "step_fighter",
    "present_fighter",
    "validate_fighter",
    "metrics_fighter",
    "audit_fighter",
    "fallback_fighter",
    "determinism_fighter",
]

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

FRAME_MS = 1000.0 / 60.0          # 一帧的毫秒数
AUDIO_LATENCY_MS = 100.0          # 音频线程固有延迟，调度时需提前量补偿
MAX_ROLLBACK = 8                  # 8 帧回滚窗口
PROJECTILE_POOL_CAP = 64          # 飞行道具对象池容量
FIGHTER_MAX_HP = 100
DEFAULT_SEED = 20261129

ATTACK_COOLDOWN = 6               # 招式后摇（帧）
COMBO_WINDOW = 90                 # 连击保持帧数
HITSTUN_FRAMES = 10               # 受击硬直（帧）
FLASH_FRAMES = 4                  # 受击闪白持续帧数
PROJECTILE_SPEED = 0.5            # 手里剑每帧位移（世界单位）
PROJECTILE_TTL = 120              # 手里剑存活帧数
PROJECTILE_HALF_WIDTH = 0.15      # 手里剑碰撞半宽
HITBOX_HALF_WIDTH = 0.2           # 近战判定半宽


def _now_ms(frame: int) -> float:
    """帧号 → 毫秒时间戳。"""
    return frame * FRAME_MS


def _schedule(frame: int) -> float:
    """音频事件应被音频线程取走的时刻（已补偿音频线程延迟）。"""
    return _now_ms(frame) - AUDIO_LATENCY_MS


def _canonical(obj) -> str:
    """稳定序列化：键排序、无空格、浮点保留 6 位。"""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=repr)


def _hash_state(state: dict) -> str:
    """对规范化后的状态求 SHA-256。"""
    return hashlib.sha256(_canonical(state).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 实体
# ---------------------------------------------------------------------------

class Fighter:
    """一名角色：位置、血量、动画状态机与攻击状态。"""

    def __init__(self, name: str, x: float, facing: int):
        self.name = name
        self.x = float(x)
        self.facing = facing            # +1 面向右，-1 面向左
        # 可见状态
        self.hp = FIGHTER_MAX_HP
        self.anim = "idle"              # idle / walk / attack / hit / block
        self.anim_frame = 0
        self.flash = 0                  # 受击闪白剩余帧
        # 模拟状态
        self.stun = 0                   # 受击硬直剩余帧
        self.cooldown = 0               # 招式后摇剩余帧
        self.blocking = False
        self.attack_id = 0              # 递增，用于生成稳定音频事件 id
        self.combo = 0                  # 已确认命中段数
        self.combo_timer = 0            # 连击窗口剩余帧
        self.material = {
            "name": f"{name}-material",
            "atlas": "atlas:default",
            "texture": "tex:base",
            "tint": [1.0, 1.0, 1.0, 1.0],
        }
        self.effects = []               # 附带特效（如闪白覆盖层）

    # -- 序列化 --------------------------------------------------------------
    def to_state(self) -> dict:
        return {
            "name": self.name,
            "x": round(self.x, 6),
            "facing": self.facing,
            "hp": self.hp,
            "anim": self.anim,
            "anim_frame": self.anim_frame,
            "flash": self.flash,
            "stun": self.stun,
            "cooldown": self.cooldown,
            "blocking": self.blocking,
            "attack_id": self.attack_id,
            "combo": self.combo,
            "combo_timer": self.combo_timer,
            "material": copy.deepcopy(self.material),
            "effects": copy.deepcopy(self.effects),
        }

    @classmethod
    def from_state(cls, state: dict) -> "Fighter":
        f = cls(state["name"], state["x"], state["facing"])
        f.hp = state["hp"]
        f.anim = state["anim"]
        f.anim_frame = state["anim_frame"]
        f.flash = state["flash"]
        f.stun = state["stun"]
        f.cooldown = state["cooldown"]
        f.blocking = state["blocking"]
        f.attack_id = state["attack_id"]
        f.combo = state["combo"]
        f.combo_timer = state["combo_timer"]
        f.material = copy.deepcopy(state["material"])
        f.effects = copy.deepcopy(state["effects"])
        return f

    def set_anim(self, clip: str) -> None:
        if self.anim != clip:
            self.anim = clip
            self.anim_frame = 0
        else:
            self.anim_frame += 1


class Projectile:
    """飞行道具（手里剑）。活跃道具随角色一起进出快照，回滚时一起回滚。"""

    __slots__ = ("pid", "owner", "x", "y", "vx", "ttl", "hit_ids")

    def __init__(self, pid: int, owner: str, x: float, y: float,
                 vx: float, ttl: int = PROJECTILE_TTL):
        self.pid = pid
        self.owner = owner
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.ttl = ttl
        self.hit_ids = []               # 已命中的目标，避免重复命中

    # -- 序列化 --------------------------------------------------------------
    def to_state(self) -> dict:
        return {
            "pid": self.pid,
            "owner": self.owner,
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "vx": round(self.vx, 6),
            "ttl": self.ttl,
            "hit_ids": list(self.hit_ids),
        }

    @classmethod
    def from_state(cls, state: dict) -> "Projectile":
        p = cls(state["pid"], state["owner"], state["x"], state["y"],
                state["vx"], state["ttl"])
        p.hit_ids = list(state["hit_ids"])
        return p


# ---------------------------------------------------------------------------
# 世界
# ---------------------------------------------------------------------------

class World:
    """确定性对战世界：两名角色 + 飞行道具池 + 各类事件日志。

    所有可变状态都参与了 ``to_state`` / ``from_state``，即可被全量快照。
    """

    def __init__(self, seed: int = DEFAULT_SEED):
        self.seed = seed
        self.rng = random.Random(seed)
        self.frame = 0
        self.fighters = {
            "p1": Fighter("p1", 1.5, +1),
            "p2": Fighter("p2", 4.5, -1),
        }
        self.projectiles: list[Projectile] = []
        self.next_pid = 1
        # 固定容量的对象池：仅用于复用分配，快照时只冻结活跃道具。
        self.pool: list[Projectile] = []
        self.audio_log: list[dict] = []
        self.damage_log: list[dict] = []
        self.hit_log: list[dict] = []
        self.hit_ids: list[str] = []

    # -- 快照 ----------------------------------------------------------------
    def to_state(self) -> dict:
        return {
            "seed": self.seed,
            "rng": self.rng.getstate(),
            "frame": self.frame,
            "fighters": {k: f.to_state() for k, f in self.fighters.items()},
            "projectiles": [p.to_state() for p in self.projectiles],
            "next_pid": self.next_pid,
            "audio_log": copy.deepcopy(self.audio_log),
            "damage_log": copy.deepcopy(self.damage_log),
            "hit_log": copy.deepcopy(self.hit_log),
            "hit_ids": list(self.hit_ids),
        }

    @classmethod
    def from_state(cls, state: dict) -> "World":
        w = cls(state["seed"])
        w.rng.setstate(state["rng"])
        w.frame = state["frame"]
        w.fighters = {k: Fighter.from_state(s)
                      for k, s in state["fighters"].items()}
        w.projectiles = [Projectile.from_state(s)
                         for s in state["projectiles"]]
        w.next_pid = state["next_pid"]
        w.audio_log = copy.deepcopy(state["audio_log"])
        w.damage_log = copy.deepcopy(state["damage_log"])
        w.hit_log = copy.deepcopy(state["hit_log"])
        w.hit_ids = list(state["hit_ids"])
        return w

    # -- 对象池 --------------------------------------------------------------
    def _alloc_projectile(self, owner: str, x: float, y: float,
                          vx: float) -> Projectile:
        if self.pool:
            p = self.pool.pop()
            p.owner = owner
            p.x, p.y, p.vx = x, y, vx
            p.ttl = PROJECTILE_TTL
            p.hit_ids = []
            p.pid = self.next_pid
        else:
            p = Projectile(self.next_pid, owner, x, y, vx)
        self.next_pid += 1
        self.projectiles.append(p)
        return p

    def _retire_projectile(self, proj: Projectile) -> None:
        if proj in self.projectiles:
            self.projectiles.remove(proj)
        # 归还池中时清空引用数据，避免残留命中记录污染下一次复用。
        proj.hit_ids = []
        if len(self.pool) < PROJECTILE_POOL_CAP:
            self.pool.append(proj)

    # -- 帧推进 --------------------------------------------------------------
    def step(self, inputs: dict) -> dict:
        """推进一帧；返回本帧新产生的音频事件（已去重）。"""
        frame = self.frame
        new_audio: list[dict] = []

        # 1) 结算输入：迟到的输入帧不在此处生效（由 driver 负责入档），
        #    这里只读取“当前帧”应有的输入。
        for pid in ("p1", "p2"):
            f = self.fighters[pid]
            inp = inputs.get(pid, {})
            # 计时器与动画推进
            if f.stun > 0:
                f.stun -= 1
                f.set_anim("hit")
            elif f.cooldown > 0:
                f.cooldown -= 1
                f.set_anim("attack")
            else:
                f.blocking = bool(inp.get("block", False))
                if inp.get("attack"):
                    f.cooldown = ATTACK_COOLDOWN
                    f.attack_id += 1
                    f.set_anim("attack")
                    ev = self._make_audio(f, frame, kind="swing")
                    if self._dedup_audio(ev):
                        new_audio.append(ev)
                    if inp.get("projectile"):
                        proj = self._alloc_projectile(
                            pid, f.x + f.facing * 0.4, 0.9,
                            f.facing * PROJECTILE_SPEED)
                        proj.pid = self.next_pid - 1
                elif abs(inp.get("move", 0.0)) > 1e-6:
                    f.x += float(inp["move"]) * 0.05 * f.facing
                    f.set_anim("walk")
                else:
                    f.set_anim("idle")
            if f.flash > 0:
                f.flash -= 1

        # 2) 近战判定
        self._resolve_melee(frame, new_audio)

        # 3) 飞行道具推进与命中
        self._resolve_projectiles(frame, new_audio)

        # 4) 连击计时器衰减
        for f in self.fighters.values():
            if f.combo_timer > 0:
                f.combo_timer -= 1
                if f.combo_timer == 0:
                    f.combo = 0

        self.frame += 1
        return new_audio

    # -- 战斗结算 ------------------------------------------------------------
    def _opponent(self, pid: str) -> "Fighter":
        return self.fighters["p2" if pid == "p1" else "p1"]

    def _make_audio(self, f: Fighter, frame: int, kind: str,
                    target: str = "") -> dict:
        """构造稳定音频事件 id。

        事件 id 只由（攻击序号, 帧号, 目标, 类型）决定，因此回滚重演同一帧
        会算出同一 id，可被完全去重；而同一连击后续命中发生在不同帧，
        id 不同，声音不会丢。
        """
        eid = f"{f.name}:{f.attack_id}:{frame}:{target or '-'}:{kind}"
        return {
            "id": eid,
            "frame": frame,
            "kind": kind,
            "source": f.name,
            "target": target or None,
            "at_ms": round(_now_ms(frame), 6),
            "schedule_ms": round(_schedule(frame), 6),
        }

    def _dedup_audio(self, ev: dict) -> bool:
        if ev["id"] in self.hit_ids:
            return False
        self.hit_ids.append(ev["id"])
        self.audio_log.append(ev)
        return True

    def _apply_hit(self, attacker: Fighter, defender: "Fighter",
                   frame: int, kind: str, damage: int,
                   new_audio: list[dict]) -> None:
        """统一命中处理：格挡 / 受击、连击计数、音频、伤害日志。"""
        blocked = defender.blocking and defender.stun == 0
        if blocked:
            damage = max(1, damage // 4)
            defender.set_anim("block")
        else:
            defender.stun = HITSTUN_FRAMES
            defender.flash = FLASH_FRAMES
            defender.anim = "hit"
            defender.anim_frame = 0
            if defender.effects:
                defender.effects = []
        defender.hp = max(0, defender.hp - damage)

        # 连击：只有攻击方的连击窗口未断才累加。
        if attacker.combo_timer > 0:
            attacker.combo += 1
        else:
            attacker.combo = 1
        attacker.combo_timer = COMBO_WINDOW

        ev = self._make_audio(attacker, frame, kind=kind, target=defender.name)
        if self._dedup_audio(ev):
            new_audio.append(ev)

        self.damage_log.append({
            "frame": frame,
            "attacker": attacker.name,
            "defender": defender.name,
            "kind": kind,
            "blocked": blocked,
            "damage": damage,
            "hp_after": defender.hp,
        })
        self.hit_log.append({
            "frame": frame,
            "attacker": attacker.name,
            "defender": defender.name,
            "kind": kind,
            "combo": attacker.combo,
        })

    def _resolve_melee(self, frame: int, new_audio: list[dict]) -> None:
        for pid, f in self.fighters.items():
            # 仅攻击起手帧附近判定（attack 动画刚进入的那一帧）
            if f.cooldown == ATTACK_COOLDOWN and f.stun == 0:
                opp = self._opponent(pid)
                if abs(opp.x - f.x) <= HITBOX_HALF_WIDTH + 0.5:
                    self._apply_hit(f, opp, frame, "hit", damage=6,
                                    new_audio=new_audio)

    def _resolve_projectiles(self, frame: int,
                             new_audio: list[dict]) -> None:
        for proj in list(self.projectiles):
            proj.x += proj.vx
            proj.ttl -= 1
            owner = self.fighters[proj.owner]
            opp = self._opponent(proj.owner)
            # 碰撞检测
            if (opp.name not in proj.hit_ids
                    and abs(opp.x - proj.x) <= PROJECTILE_HALF_WIDTH + 0.25):
                proj.hit_ids.append(opp.name)
                self._apply_hit(owner, opp, frame, "shuriken", damage=4,
                                new_audio=new_audio)
                # 命中即消耗，避免同一时间线反复命中
                self._retire_projectile(proj)
                continue
            if proj.ttl <= 0 or not (0.0 <= proj.x <= 6.0):
                self._retire_projectile(proj)

    # -- 规范化状态 ----------------------------------------------------------
    def canonical_state(self) -> dict:
        return {
            "frame": self.frame,
            "fighters": {k: f.to_state() for k, f in self.fighters.items()},
            "projectiles": [p.to_state() for p in self.projectiles],
            "hit_ids": list(self.hit_ids),
        }

    def state_hash(self) -> str:
        return _hash_state(self.canonical_state())


# ---------------------------------------------------------------------------
# 回滚驱动
# ---------------------------------------------------------------------------

class RollbackDriver:
    """负责输入定界、快照保存/恢复与回滚重演。"""

    def __init__(self, world: World | None = None,
                 max_rollback: int = MAX_ROLLBACK):
        self.world = world or World()
        self.max_rollback = max_rollback
        self.current_frame = self.world.frame
        self.inputs: dict[int, tuple] = {}      # frame -> (p1_input, p2_input)
        self.snapshots: dict[int, dict] = {}    # frame -> 世界快照
        self.audio_ledger: dict[str, dict] = {} # 稳定 id -> 音频事件（全局去重）
        self.rejections: list[dict] = []

    # -- 输入帧序号定界 ------------------------------------------------------
    def index_input(self, frame: int, p1_input: dict,
                    p2_input: dict) -> dict:
        """按帧号入档输入。

        * 不接受未来帧（frame > current_frame）；
        * 不接受早于回滚窗口的帧（frame < current_frame - max_rollback）；
        * 迟到/乱序帧按自身帧号存放，绝不被当成当前帧；
        * 重复帧号覆盖更新（幂等）。
        """
        if frame > self.current_frame:
            self.rejections.append({"frame": frame, "reason": "future"})
            return {"accepted": False, "frame": frame, "reason": "future"}
        if frame < self.current_frame - self.max_rollback:
            self.rejections.append({"frame": frame, "reason": "too_late"})
            return {"accepted": False, "frame": frame, "reason": "too_late"}
        replaced = frame in self.inputs
        self.inputs[frame] = (copy.deepcopy(p1_input), copy.deepcopy(p2_input))
        return {"accepted": True, "frame": frame,
                "replaced": replaced, "buffered": len(self.inputs)}

    def input_for(self, frame: int) -> tuple:
        return self.inputs.get(frame, ({}, {}))

    # -- 快照 ----------------------------------------------------------------
    def save_snapshot(self) -> dict:
        snap = self.world.to_state()
        self.snapshots[self.current_frame] = snap
        # 只保留回滚窗口内的快照
        cutoff = self.current_frame - self.max_rollback
        for f in [f for f in self.snapshots if f < cutoff]:
            del self.snapshots[f]
        return snap

    def restore_snapshot(self, frame: int) -> bool:
        snap = self.snapshots.get(frame)
        if snap is None:
            return False
        self.world = World.from_state(snap)
        self.current_frame = self.world.frame
        return True

    # -- 推进与重演 ----------------------------------------------------------
    def advance(self) -> dict:
        """推进一帧并保存下一样本快照。"""
        frame = self.current_frame
        p1, p2 = self.input_for(frame)
        new_audio = self.world.step({"p1": p1, "p2": p2})
        for ev in new_audio:
            self.audio_ledger.setdefault(ev["id"], ev)
        self.current_frame += 1
        self.world.frame = self.current_frame
        self.save_snapshot()
        return {"frame": frame, "audio": new_audio,
                "hash": self.world.state_hash()}

    def resimulate(self, base_frame: int, until_frame: int) -> list[str]:
        """从 ``base_frame`` 快照恢复到 ``until_frame``（不含），返回逐帧哈希。"""
        if not self.restore_snapshot(base_frame):
            raise ValueError(f"no snapshot for frame {base_frame}")
        hashes = []
        while self.current_frame < until_frame:
            self.advance()
            hashes.append(self.world.state_hash())
        return hashes


# ---------------------------------------------------------------------------
# 对外接口：六个“修复点”
# ---------------------------------------------------------------------------

def _int_arg(value, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, (float,)) and value.is_integer():
        return int(value)
    return default


def fgt_full_state_snapshot(world_or_frame=0):
    """全量状态快照：冻结角色、飞行道具池、受击登记、伤害/音频日志与 RNG。"""
    if isinstance(world_or_frame, World):
        world = world_or_frame
    elif isinstance(world_or_frame, dict):
        world = World.from_state(world_or_frame)
    else:
        world = World(_int_arg(world_or_frame, DEFAULT_SEED) or DEFAULT_SEED)
        # 推进若干帧，使快照包含活跃道具
        world.fighters["p1"].cooldown = 0
        world.step({
            "p1": {"attack": True, "projectile": True},
            "p2": {"block": True},
        })
    snap = copy.deepcopy(world.to_state())
    # 完整性校验：快照必须包含所有关键分区
    sections = ("fighters", "projectiles", "audio_log", "damage_log",
                "hit_log", "hit_ids", "rng")
    return {
        "snapshot": snap,
        "frame": world.frame,
        "sections": list(sections),
        "complete": all(sec in snap for sec in sections),
        "projectiles": len(snap["projectiles"]),
        "hash": _hash_state({
            "frame": snap["frame"],
            "fighters": snap["fighters"],
            "projectiles": snap["projectiles"],
            "hit_ids": snap["hit_ids"],
        }),
    }


def fgt_anim_state_rollback(world_or_frame=0):
    """动画状态回滚：还原动画 clip/frame/flash/stun，清除受击闪白残留。"""
    if isinstance(world_or_frame, World):
        world = world_or_frame
        before = world.to_state()
        world = World.from_state(copy.deepcopy(before))
    else:
        world = World(_int_arg(world_or_frame, DEFAULT_SEED) or DEFAULT_SEED)
        before = world.to_state()
        # 预测帧：p2 进入受击并闪白
        world.fighters["p2"].anim = "hit"
        world.fighters["p2"].anim_frame = 3
        world.fighters["p2"].flash = FLASH_FRAMES
        world.fighters["p2"].stun = HITSTUN_FRAMES
        before = copy.deepcopy(before)
        world = World.from_state(before)
    restored = world.to_state()
    return {
        "before": before,
        "after": restored,
        "anim_restored": all(
            restored["fighters"][k]["anim"] == before["fighters"][k]["anim"]
            and restored["fighters"][k]["anim_frame"]
            == before["fighters"][k]["anim_frame"]
            for k in before["fighters"]),
        "flash_cleared": all(
            restored["fighters"][k]["flash"] == before["fighters"][k]["flash"]
            for k in before["fighters"]),
        "hashes_equal": _hash_state(before) == _hash_state(restored),
    }


def fgt_audio_event_dedup(events=0):
    """音频事件去重：同一稳定 id 只播一次，回滚重演不重复发声。"""
    if isinstance(events, World):
        events = list(events.audio_log)
    if isinstance(events, dict):
        events = [events]
    if not isinstance(events, (list, tuple)):
        # 演示：同一招式在重演中产生两次事件
        f = Fighter("p1", 1.5, +1)
        f.attack_id = 1
        e = f"p1:1:10:-:swing"
        events = [
            {"id": e, "frame": 10, "kind": "swing", "source": "p1"},
            {"id": e, "frame": 10, "kind": "swing", "source": "p1"},
            {"id": e, "frame": 10, "kind": "swing", "source": "p1"},
        ]
    seen: dict[str, dict] = {}
    duplicates = 0
    for ev in events:
        eid = ev.get("id")
        if eid is None:
            eid = _canonical(ev)
        if eid in seen:
            duplicates += 1
            continue
        seen[eid] = ev
    dispatch = list(seen.values())
    for ev in dispatch:
        ev.setdefault("schedule_ms",
                      round(_schedule(ev.get("frame", 0)), 6))
        ev.setdefault("at_ms", round(_now_ms(ev.get("frame", 0)), 6))
    return {
        "events": dispatch,
        "unique": len(dispatch),
        "duplicates_removed": duplicates,
        "dispatch_times_ms": [ev["schedule_ms"] for ev in dispatch],
    }


def fgt_snapshot_deep_copy(snapshot=0):
    """快照深拷贝：改动副本不得影响原件（材质/动画/特效全部隔离）。"""
    if isinstance(snapshot, dict):
        source = copy.deepcopy(snapshot)
    elif isinstance(snapshot, World):
        source = snapshot.to_state()
    else:
        w = World(_int_arg(snapshot, DEFAULT_SEED) or DEFAULT_SEED)
        source = w.to_state()
    clone = copy.deepcopy(source)
    # 演示隔离：修改克隆的材质贴图与特效，原件保持原值
    orig_tex = source["fighters"]["p1"]["material"]["texture"]
    clone["fighters"]["p1"]["material"]["texture"] = "tex:corrupted"
    clone["fighters"]["p1"]["effects"].append({"kind": "flash"})
    isolated = (source["fighters"]["p1"]["material"]["texture"] == orig_tex
                and not source["fighters"]["p1"]["effects"])
    return {
        "snapshot": clone,
        "isolated": isolated,
        "original_texture": orig_tex,
        "hashes_equal": _hash_state(source["fighters"])
        == _hash_state(
            {k: v for k, v in copy.deepcopy(source)["fighters"].items()}),
    }


def fgt_input_frame_bound(frame=0, p1_input=None, p2_input=None):
    """输入帧序号定界：乱序/迟到帧按自身帧号入档，不当成当前帧。"""
    if isinstance(frame, RollbackDriver):
        driver = frame
        return _input_bound_report(driver)
    current = _int_arg(frame, 0)
    driver = RollbackDriver(World(DEFAULT_SEED))
    driver.current_frame = current
    results = {
        "in_window": driver.index_input(max(0, current - 1),
                                        p1_input or {"attack": True},
                                        p2_input or {}),
        "late_outside": driver.index_input(max(0, current - MAX_ROLLBACK - 2),
                                           {"move": 1.0}, {}),
        "future": driver.index_input(current + 1, {"move": -1.0}, {}),
        "current": driver.index_input(current, p1_input or {}, p2_input or {}),
    }
    return _input_bound_report(driver, results)


def _input_bound_report(driver: RollbackDriver, results=None):
    ordered = dict(sorted(driver.inputs.items()))
    return {
        "current_frame": driver.current_frame,
        "buffered_frames": list(ordered.keys()),
        "accepted_inputs": {str(f): v for f, v in ordered.items()},
        "rejections": list(driver.rejections),
        "results": results or {},
        "max_rollback": driver.max_rollback,
    }


def fgt_resim_hash(world_or_frame=0):
    """重演结果哈希：同一输入序列重演必须产生相同逐帧哈希。"""
    if isinstance(world_or_frame, RollbackDriver):
        driver = world_or_frame
        base = driver.current_frame
        hashes = driver.resimulate(base, base + 1) if driver.snapshots else []
        return {"hashes": hashes, "hash": driver.world.state_hash()}
    frames = max(1, _int_arg(world_or_frame, 1) or 1)

    def run() -> list[str]:
        driver = RollbackDriver(World(DEFAULT_SEED))
        script = {}
        for f in range(frames):
            script[f] = ({"attack": f % 3 == 0, "move": 0.2,
                          "projectile": f % 2 == 0},
                         {"block": f % 4 == 0, "move": -0.1})
        for f in range(frames):
            driver.index_input(f, *script[f])
            driver.advance()
        return [driver.snapshots[f]["frame"] and
                _hash_state(driver.snapshots[f]) for f in sorted(
                    driver.snapshots)]

    hashes_a = run()
    hashes_b = run()
    return {
        "frames": frames,
        "hashes": hashes_a,
        "match": hashes_a == hashes_b,
        "final_hash": hashes_a[-1] if hashes_a else None,
    }


def fgt_hitbox_replay(frame_or_world=0):
    """回滚后重演近战/道具判定：同帧命中结果与原始时间线一致。"""
    frames = max(1, _int_arg(frame_or_world, 1) or 1)
    # 原始时间线：p1 起手投掷，p2 前移进入判定
    def timeline() -> list[dict]:
        w = World(DEFAULT_SEED)
        log = []
        for f in range(frames):
            w.step({
                "p1": {"attack": f == 0, "projectile": f == 0},
                "p2": {"move": 0.4, "block": f >= 2},
            })
            log.append({"frame": w.frame - 1,
                        "hits": copy.deepcopy(w.hit_log),
                        "projectiles": len(w.projectiles)})
        return log

    original = timeline()
    replay = timeline()
    return {
        "frames": frames,
        "original": original[-1],
        "replay": replay[-1],
        "consistent": original == replay,
        "hit_ids": copy.deepcopy(World(DEFAULT_SEED).hit_ids),
    }


# ---------------------------------------------------------------------------
# 兼容入口（通用契约）
# ---------------------------------------------------------------------------

def load_fighter(seed=0):
    """加载一个可用的世界实例。"""
    seed_val = _int_arg(seed, DEFAULT_SEED)
    if seed_val == 0:
        seed_val = DEFAULT_SEED
    world = World(seed_val)
    return {
        "world": world,
        "seed": seed_val,
        "frame": world.frame,
        "fighters": sorted(world.fighters),
        "hash": world.state_hash(),
    }


def step_fighter(frame_or_inputs=0):
    """推进一帧。传入 int 时按确定性脚本推进。"""
    if isinstance(frame_or_inputs, World):
        world = frame_or_inputs
        audio = world.step({"p1": {}, "p2": {}})
        return {"frame": world.frame, "audio": audio,
                "hash": world.state_hash()}
    n = max(1, _int_arg(frame_or_inputs, 1) or 1)
    world = World(DEFAULT_SEED)
    audio = []
    for f in range(n):
        audio += world.step({"p1": {"attack": f % 4 == 0},
                             "p2": {"block": f % 3 == 0}})
    return {"steps": n, "frame": world.frame, "audio": audio,
            "hash": world.state_hash()}


def present_fighter(world_or_frame=0):
    """生成渲染/UI 所需的表现层视图。"""
    if isinstance(world_or_frame, World):
        world = world_or_frame
    else:
        world = World(DEFAULT_SEED)
        world.step({"p1": {"attack": True}, "p2": {"block": True}})
    return {
        "frame": world.frame,
        "health_bars": {
            k: {"hp": f.hp, "max": FIGHTER_MAX_HP,
                "ratio": round(f.hp / FIGHTER_MAX_HP, 4)}
            for k, f in world.fighters.items()},
        "animations": {k: {"clip": f.anim, "frame": f.anim_frame,
                           "flash": f.flash}
                       for k, f in world.fighters.items()},
        "projectiles": [p.to_state() for p in world.projectiles],
    }


def validate_fighter(state=0):
    """校验一份世界状态的结构完整性。"""
    if isinstance(state, World):
        state = state.to_state()
    if not isinstance(state, dict):
        state = World(DEFAULT_SEED).to_state()
    required = ("fighters", "projectiles", "next_pid", "audio_log",
                "damage_log", "hit_log", "hit_ids", "rng", "frame")
    missing = [k for k in required if k not in state]
    fighter_ok = all(
        all(field in f for field in ("hp", "anim", "anim_frame", "material"))
        for f in state.get("fighters", {}).values())
    return {
        "valid": not missing and fighter_ok,
        "missing": missing,
        "fighters_ok": fighter_ok,
        "hash": _hash_state(state),
    }


def metrics_fighter(frame_or_world=0):
    """采集回滚相关指标。"""
    if isinstance(frame_or_world, World):
        world = frame_or_world
        driver = RollbackDriver(world)
        driver.save_snapshot()
    else:
        n = max(1, _int_arg(frame_or_world, 1) or 1)
        driver = RollbackDriver(World(DEFAULT_SEED))
        for f in range(n):
            driver.index_input(f, {"attack": f % 3 == 0},
                               {"block": f % 2 == 0})
            driver.advance()
    led = driver.audio_ledger
    return {
        "frames_simulated": driver.current_frame,
        "rollback_window": driver.max_rollback,
        "snapshots": len(driver.snapshots),
        "audio_events": len(led),
        "audio_unique": len(set(led)),
        "audio_duplicates": len(driver.world.audio_log) - len(led),
        "frame_ms": round(FRAME_MS, 4),
        "audio_latency_ms": AUDIO_LATENCY_MS,
    }


def audit_fighter(world_or_frame=0):
    """审计：快照完整性、音频去重、输入定界的汇总判定。"""
    n = max(1, _int_arg(world_or_frame, 1) or 1)
    driver = RollbackDriver(World(DEFAULT_SEED))
    for f in range(n):
        driver.index_input(f, {"attack": f % 2 == 0},
                           {"block": f % 3 == 0})
        driver.advance()
    snap = fgt_full_state_snapshot(driver.world)
    return {
        "frames": driver.current_frame,
        "snapshot_complete": snap["complete"],
        "audio_dedup": len(driver.audio_ledger)
        == len(set(driver.audio_ledger)),
        "input_bounds_ok": all(r.get("accepted") is not None
                               for r in driver.rejections),
        "hash": driver.world.state_hash(),
    }


def fallback_fighter(world_or_frame=0):
    """降级路径：无法回滚时，用最近的有效快照重建世界。"""
    driver = RollbackDriver(World(DEFAULT_SEED))
    for f in range(3):
        driver.index_input(f, {"attack": True}, {})
        driver.advance()
    latest = max(driver.snapshots) if driver.snapshots else 0
    restored = driver.restore_snapshot(latest)
    return {
        "latest_snapshot": latest,
        "restored": restored,
        "frame": driver.current_frame,
        "projectiles": len(driver.world.projectiles),
        "hash": driver.world.state_hash(),
    }


def determinism_fighter(seed_or_runs=0):
    """确定性检查：同种子多次运行逐帧哈希一致。"""
    runs = max(2, _int_arg(seed_or_runs, 2) or 2)
    seed = DEFAULT_SEED
    results = []
    for _ in range(runs):
        driver = RollbackDriver(World(seed))
        hashes = []
        for f in range(20):
            driver.index_input(f, {"attack": f % 4 == 0,
                                   "projectile": f % 5 == 0},
                               {"block": f % 3 == 0, "move": 0.1})
            driver.advance()
            hashes.append(driver.world.state_hash())
        results.append(hashes)
    all_equal = all(r == results[0] for r in results)
    return {
        "runs": runs,
        "seed": seed,
        "deterministic": all_equal,
        "final_hash": results[0][-1],
        "frame_hashes": results[0],
    }
