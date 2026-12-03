"""学習マップ上で仮想フェロモン（最短経路・揮発・P2P共有・キューブ回収分担）を管理する。"""

import json
import math
from pathlib import Path
from threading import Lock
import time


DEFAULT_SAVE_PATH = Path("data") / "pheromones" / "pheromone_field.json"
MAX_PHEROMONE = 100.0
MIN_PHEROMONE = 0.05
DEFAULT_OBSTACLE_RADIUS_MM = 38.0
GOAL_MATCH_TOLERANCE_MM = 100.0
SHARED_CUBE_TTL_SEC = 90.0
SHARED_CUBE_MERGE_MM = 100.0
GOAL_CUBE_IGNORE_MM = 140.0


class PheromoneField:
    """2Dグリッド上でスタート↔ゴール間の最短経路フェロモンと共有キューブを管理する。"""

    def __init__(
        self,
        *,
        table=None,
        inset_mm=62.5,
        cell_size_mm=40.0,
        start_mm=(0.0, 0.0),
        goal_mm=None,
        evaporation_half_life_sec=180.0,
        deposit_constant=6000.0,
        save_path=DEFAULT_SAVE_PATH,
        load_existing=False,
    ):
        self.table = table
        self.inset_mm = float(inset_mm)
        self.cell_size_mm = float(cell_size_mm)
        self.evaporation_half_life_sec = float(evaporation_half_life_sec)
        self.deposit_constant = float(deposit_constant)
        self.save_path = Path(save_path)

        self._lock = Lock()
        self._start_mm = (
            (float(start_mm[0]), float(start_mm[1])) if start_mm is not None else None
        )
        self._goal_mm = (
            (float(goal_mm[0]), float(goal_mm[1])) if goal_mm is not None else None
        )
        self._layers = {"goal": {}, "home": {}}
        self._blocked = {}
        self._best_length_mm = None
        self._best_path_cells = []
        self._return_home_requested = False
        self._resume_requested = False
        self._last_evaporate_time = time.monotonic()

        # 複数台でのキューブ回収分担用ステート
        self._robot_id = ""
        self._is_idle = False
        self._robot_pos = None
        self._active_target_cube = None
        self._local_failed_cubes = ()
        self._shared_cubes = []      # [((x, y), expire_at)] 未回収の共有キューブ
        self._assigned_cube = None   # 他機体から引き受けた回収対象座標 (x, y)
        self._conflict_yield_cube = None
        self._dispatch_cb = None

        if load_existing:
            self.load_json()

    # ---------------------------------------------------------
    # 協調回収コールバック・自機状態管理
    # ---------------------------------------------------------
    def set_robot_id(self, robot_id):
        with self._lock:
            self._robot_id = str(robot_id or "")

    def set_dispatch_callback(self, callback):
        with self._lock:
            self._dispatch_cb = callback

    def set_worker_state(
        self,
        *,
        is_idle,
        pos=None,
        active_cube=None,
        failed_cubes=(),
    ):
        with self._lock:
            self._is_idle = bool(is_idle) and (self._assigned_cube is None)
            if pos is not None:
                self._robot_pos = (float(pos[0]), float(pos[1]))
            if active_cube is not None:
                self._active_target_cube = (float(active_cube[0]), float(active_cube[1]))
            elif self._assigned_cube is None:
                self._active_target_cube = None
            self._local_failed_cubes = tuple(
                (float(p[0]), float(p[1])) for p in failed_cubes
            )

    def _prune_shared_cubes_locked(self, now):
        self._shared_cubes = [
            (pt, exp) for pt, exp in self._shared_cubes if now < exp
        ]

    def has_pending_cubes(self):
        now = time.monotonic()
        with self._lock:
            self._prune_shared_cubes_locked(now)
            return bool(self._shared_cubes)

    def request_dispatch(self, *, force=False):
        with self._lock:
            cb = self._dispatch_cb
            has_pending = bool(self._shared_cubes)
        if has_pending and callable(cb):
            cb(force=force)

    def report_extra_cubes(self, points, *, dispatch=True):
        """
        自機が今すぐ取れない余剰キューブを共有リストへ登録し、必要なら空きCozmoへ通知する。
        戻り値: 新規登録されたキューブ数
        """
        if not points:
            return 0
        now = time.monotonic()
        added = 0
        cb = None

        with self._lock:
            self._prune_shared_cubes_locked(now)
            for raw in points:
                pt = (float(raw[0]), float(raw[1]))
                if not self.is_inside_drive_area(pt, allow_near_edge=True):
                    continue
                if (
                    self._goal_mm is not None
                    and math.hypot(pt[0] - self._goal_mm[0], pt[1] - self._goal_mm[1])
                    <= GOAL_CUBE_IGNORE_MM
                ):
                    continue
                if (
                    self._active_target_cube is not None
                    and math.hypot(
                        pt[0] - self._active_target_cube[0],
                        pt[1] - self._active_target_cube[1],
                    )
                    <= SHARED_CUBE_MERGE_MM
                ):
                    continue

                matched_idx = None
                for idx, (known, _) in enumerate(self._shared_cubes):
                    if math.hypot(pt[0] - known[0], pt[1] - known[1]) <= SHARED_CUBE_MERGE_MM:
                        matched_idx = idx
                        break

                if matched_idx is not None:
                    self._shared_cubes[matched_idx] = (pt, now + SHARED_CUBE_TTL_SEC)
                else:
                    self._shared_cubes.append((pt, now + SHARED_CUBE_TTL_SEC))
                    added += 1
            if dispatch and self._shared_cubes:
                cb = self._dispatch_cb

        if added > 0:
            if dispatch:
                print(f"📢 余剰キューブ {added}個 を空きCozmoへ共有します。")
            else:
                print(f"📌 運搬中に余剰キューブ {added}個 を記憶しました（設置後に共有）。")
        if callable(cb):
            cb(force=(added > 0))
        return added

    def remove_shared_cube_near(self, point, radius_mm=SHARED_CUBE_MERGE_MM + 15.0):
        if point is None:
            return
        px, py = float(point[0]), float(point[1])
        with self._lock:
            self._shared_cubes = [
                (pt, exp)
                for pt, exp in self._shared_cubes
                if math.hypot(pt[0] - px, pt[1] - py) > radius_mm
            ]
            if (
                self._assigned_cube is not None
                and math.hypot(self._assigned_cube[0] - px, self._assigned_cube[1] - py)
                <= radius_mm
            ):
                self._assigned_cube = None

    def claim_delegated_cube(self):
        """他機体から引き受けた回収依頼があれば取り出して返す。"""
        with self._lock:
            cube = self._assigned_cube
            self._assigned_cube = None
            if cube is not None:
                self._active_target_cube = cube
                self._is_idle = False
            return cube

    def consume_conflict_yield(self, active_pickup):
        """同じキューブを他機体（優先ID）が担当していた場合 True を返す。"""
        if active_pickup is None:
            return False
        with self._lock:
            conflict = self._conflict_yield_cube
            self._conflict_yield_cube = None
            if conflict is None:
                return False
            return (
                math.hypot(conflict[0] - active_pickup[0], conflict[1] - active_pickup[1])
                <= SHARED_CUBE_MERGE_MM
            )

    # ---------------------------------------------------------
    # 座標変換・安全領域チェック・スタート/ゴール管理・停止/再開要求
    # ---------------------------------------------------------
    def world_to_cell(self, x_mm, y_mm):
        return (
            int(math.floor(x_mm / self.cell_size_mm + 0.5)),
            int(math.floor(y_mm / self.cell_size_mm + 0.5)),
        )

    def cell_to_world(self, gx, gy):
        return (gx * self.cell_size_mm, gy * self.cell_size_mm)

    def is_inside_drive_area(self, point_mm, *, allow_near_edge=False):
        if self.table is None:
            return True
        margin = 0.0 if allow_near_edge else self.inset_mm
        return min(self.table.clearances(point_mm)) > margin

    def get_start(self):
        with self._lock:
            return self._start_mm

    def get_goal(self):
        with self._lock:
            return self._goal_mm

    def request_return_home(self):
        with self._lock:
            self._return_home_requested = True
            self._resume_requested = False
            self._is_idle = False
        print("🏠 初期位置（角）へ戻り、3点タッチ位置・角度補正を行って停止します。")

    def is_return_home_requested(self):
        with self._lock:
            return self._return_home_requested

    def clear_return_home(self):
        with self._lock:
            self._return_home_requested = False

    def request_resume(self):
        with self._lock:
            self._resume_requested = True
            self._return_home_requested = False

    def consume_resume_request(self):
        with self._lock:
            requested = self._resume_requested
            self._resume_requested = False
            return requested

    def set_start(self, x_mm, y_mm, *, allow_near_edge=False):
        point = (float(x_mm), float(y_mm))
        if not self.is_inside_drive_area(point, allow_near_edge=allow_near_edge):
            print("⚠️ 机の安全エリア外のためスタート地点を設定できません。もう少し内側を指定してください。")
            return False
        with self._lock:
            self._start_mm = point
        print(f"🟢 Start地点を設定: X={point[0]:.0f}mm, Y={point[1]:.0f}mm")
        return True

    def set_goal(self, x_mm, y_mm, *, allow_near_edge=False, trigger_resume=False):
        point = (float(x_mm), float(y_mm))
        if not self.is_inside_drive_area(point, allow_near_edge=allow_near_edge):
            print("⚠️ 机の安全エリア外のためゴール地点を設定できません。もう少し内側を指定してください。")
            return False
        with self._lock:
            self._goal_mm = point
            self._best_length_mm = None
            self._best_path_cells = []
            self._return_home_requested = False
            if trigger_resume:
                self._resume_requested = True
        print(f"🎯 Goal地点を設定: X={point[0]:.0f}mm, Y={point[1]:.0f}mm")
        return True

    def clear_pheromones(self):
        with self._lock:
            self._layers = {"goal": {}, "home": {}}
            self._blocked.clear()
            self._best_length_mm = None
            self._best_path_cells = []
            self._shared_cubes.clear()
            self._assigned_cube = None
        print("🧹 フェロモンマップを初期化しました。")

    # ---------------------------------------------------------
    # 揮発・障害物マーク・フェロモン強化
    # ---------------------------------------------------------
    def _evaporate_locked(self, now=None):
        now = time.monotonic() if now is None else now
        elapsed = now - self._last_evaporate_time
        if elapsed < 0.5:
            return
        self._last_evaporate_time = now

        if self.evaporation_half_life_sec <= 0:
            return
        decay = 0.5 ** (elapsed / self.evaporation_half_life_sec)

        for layer in self._layers.values():
            expired = []
            for cell, value in layer.items():
                new_value = value * decay
                if new_value < MIN_PHEROMONE:
                    expired.append(cell)
                else:
                    layer[cell] = new_value
            for cell in expired:
                del layer[cell]

        block_expire = now - max(90.0, self.evaporation_half_life_sec)
        for cell in [c for c, t in self._blocked.items() if t < block_expire]:
            del self._blocked[cell]

    def mark_obstacle(self, x_mm, y_mm, radius_mm=DEFAULT_OBSTACLE_RADIUS_MM):
        """ポーン等の障害物周辺を通行不可セルとしてマークし、その場のフェロモンを弱める。"""
        center_gx, center_gy = self.world_to_cell(x_mm, y_mm)
        span = int(math.ceil(radius_mm / self.cell_size_mm))
        now = time.monotonic()

        with self._lock:
            for dx in range(-span, span + 1):
                for dy in range(-span, span + 1):
                    cell = (center_gx + dx, center_gy + dy)
                    wx, wy = self.cell_to_world(*cell)
                    if math.hypot(wx - x_mm, wy - y_mm) <= radius_mm:
                        self._blocked[cell] = now
                        for layer in self._layers.values():
                            if cell in layer:
                                layer[cell] *= 0.15

    def is_blocked_cell(self, cell):
        with self._lock:
            self._evaporate_locked()
            return cell in self._blocked

    def get_value(self, layer_name, cell):
        with self._lock:
            self._evaporate_locked()
            return self._layers.get(layer_name, {}).get(cell, 0.0)

    def deposit_breadcrumb(self, layer_name, x_mm, y_mm, amount=0.25):
        cell = self.world_to_cell(x_mm, y_mm)
        with self._lock:
            self._evaporate_locked()
            if cell in self._blocked:
                return
            layer = self._layers.setdefault(layer_name, {})
            layer[cell] = min(MAX_PHEROMONE, layer.get(cell, 0.0) + float(amount))

    @staticmethod
    def remove_loops(cells):
        """自己交差（無駄な寄り道・ループ）を除去して最短化する。"""
        simplified = []
        seen_index = {}
        for cell in cells:
            if simplified and simplified[-1] == cell:
                continue
            if cell in seen_index:
                cut = seen_index[cell]
                for removed in simplified[cut + 1 :]:
                    seen_index.pop(removed, None)
                simplified = simplified[: cut + 1]
            else:
                seen_index[cell] = len(simplified)
                simplified.append(cell)
        return simplified

    @staticmethod
    def _expand_line_cells(cell_a, cell_b):
        ax, ay = cell_a
        bx, by = cell_b
        steps = max(abs(bx - ax), abs(by - ay), 1)
        return [
            (
                int(round(ax + (bx - ax) * i / steps)),
                int(round(ay + (by - ay) * i / steps)),
            )
            for i in range(steps + 1)
        ]

    def reinforce_path(self, raw_points_mm, layer_name="goal"):
        """
        到達時に、ループ除去後の経路長 L に反比例する
        フェロモン (Δτ = Q / L) を付与する。短い経路ほど濃くなる。
        """
        if len(raw_points_mm) < 2:
            return None

        raw_cells = [self.world_to_cell(x, y) for x, y in raw_points_mm]
        cleaned_cells = self.remove_loops(raw_cells)
        if len(cleaned_cells) < 2:
            return None

        dense_cells = [cleaned_cells[0]]
        for nxt in cleaned_cells[1:]:
            for c in self._expand_line_cells(dense_cells[-1], nxt)[1:]:
                if c != dense_cells[-1]:
                    dense_cells.append(c)

        length_mm = 0.0
        for a, b in zip(dense_cells, dense_cells[1:]):
            length_mm += math.hypot(
                (b[0] - a[0]) * self.cell_size_mm,
                (b[1] - a[1]) * self.cell_size_mm,
            )
        length_mm = max(length_mm, self.cell_size_mm)

        deposit = min(35.0, self.deposit_constant / length_mm)

        with self._lock:
            self._evaporate_locked()
            for target_layer in ("goal", "home"):
                layer = self._layers.setdefault(target_layer, {})
                weight = 1.0 if target_layer == layer_name else 0.8
                for cell in dense_cells:
                    if cell in self._blocked:
                        continue
                    layer[cell] = min(
                        MAX_PHEROMONE, layer.get(cell, 0.0) + deposit * weight
                    )

            is_new_best = (
                self._best_length_mm is None or length_mm < self._best_length_mm
            )
            if is_new_best:
                self._best_length_mm = length_mm
                self._best_path_cells = list(dense_cells)

        print(
            f"🐜 フェロモン強化({layer_name}): "
            f"経路長 {length_mm / 10:.1f}cm ({len(dense_cells)}マス) → +{deposit:.2f}"
            + (" ★最短更新！" if is_new_best else "")
        )
        return length_mm

    # ---------------------------------------------------------
    # 相互通信用（Bluetooth / TCP の extra 領域）
    # ---------------------------------------------------------
    def export_packet_data(self, pawns=(), max_cells=80):
        """高濃度フェロモン・最短経路・確定ポーン・共有キューブを通信用辞書へ出力する。"""
        now = time.monotonic()
        with self._lock:
            self._evaporate_locked(now)
            self._prune_shared_cubes_locked(now)
            goal_layer = self._layers.get("goal", {})
            top_cells = sorted(
                goal_layer.items(), key=lambda item: item[1], reverse=True
            )[:max_cells]

            claimed = self._assigned_cube or self._active_target_cube

            return {
                "type": "pheromone_sync",
                "cell_mm": self.cell_size_mm,
                "start": (
                    [round(self._start_mm[0], 1), round(self._start_mm[1], 1)]
                    if self._start_mm is not None
                    else None
                ),
                "goal": (
                    [round(self._goal_mm[0], 1), round(self._goal_mm[1], 1)]
                    if self._goal_mm is not None
                    else None
                ),
                "best_len": (
                    round(self._best_length_mm, 1)
                    if self._best_length_mm is not None
                    else None
                ),
                "cells": [
                    [gx, gy, round(val, 2)]
                    for (gx, gy), val in top_cells
                    if val >= MIN_PHEROMONE
                ],
                "best_path": [[gx, gy] for gx, gy in self._best_path_cells[:80]],
                "pawns": [[round(p[0], 1), round(p[1], 1)] for p in pawns],
                "idle": self._is_idle,
                "pending_cubes": [
                    [round(pt[0], 1), round(pt[1], 1)]
                    for pt, _ in self._shared_cubes[:8]
                ],
                "claimed_cube": (
                    [round(claimed[0], 1), round(claimed[1], 1)]
                    if claimed is not None
                    else None
                ),
            }

    def merge_packet_data(self, extra_data, sender_id="Peer"):
        """
        相手機体から受信したフェロモン・ポーン・キューブ回収分担情報を統合する。
        戻り値: (統合セル数, 受信したポーン座標のリスト)
        """
        if not isinstance(extra_data, dict):
            return 0, []
        if extra_data.get("type") != "pheromone_sync":
            return 0, []

        peer_cells = extra_data.get("cells", [])
        peer_best_len = extra_data.get("best_len")
        peer_best_path = extra_data.get("best_path", [])
        peer_goal = extra_data.get("goal")
        raw_pawns = extra_data.get("pawns", [])
        raw_pending_cubes = extra_data.get("pending_cubes", [])
        raw_claimed_cube = extra_data.get("claimed_cube")

        peer_pawns = []
        for item in raw_pawns:
            if isinstance(item, list) and len(item) == 2:
                px, py = float(item[0]), float(item[1])
                peer_pawns.append((px, py))
                self.mark_obstacle(px, py)

        merged_count = 0
        improved_best = False
        skipped_by_goal = False
        accepted_cube = None
        peer_took_cube = None
        yielded_cube = None
        now = time.monotonic()

        with self._lock:
            self._evaporate_locked(now)
            self._prune_shared_cubes_locked(now)

            if isinstance(peer_goal, list) and len(peer_goal) == 2:
                candidate_goal = (float(peer_goal[0]), float(peer_goal[1]))
                if self._goal_mm is None:
                    if self.is_inside_drive_area(candidate_goal, allow_near_edge=True):
                        self._goal_mm = candidate_goal
                elif (
                    math.hypot(
                        self._goal_mm[0] - candidate_goal[0],
                        self._goal_mm[1] - candidate_goal[1],
                    )
                    > GOAL_MATCH_TOLERANCE_MM
                ):
                    skipped_by_goal = True

            # 1. 相手が担当中のキューブを自機の未割当リストから除外（＋同時競合時はID優先で譲る）
            if isinstance(raw_claimed_cube, list) and len(raw_claimed_cube) == 2:
                cx, cy = float(raw_claimed_cube[0]), float(raw_claimed_cube[1])
                before_len = len(self._shared_cubes)
                self._shared_cubes = [
                    (pt, exp)
                    for pt, exp in self._shared_cubes
                    if math.hypot(pt[0] - cx, pt[1] - cy) > SHARED_CUBE_MERGE_MM
                ]
                if len(self._shared_cubes) < before_len:
                    peer_took_cube = (cx, cy)

                if (
                    self._active_target_cube is not None
                    and math.hypot(
                        self._active_target_cube[0] - cx,
                        self._active_target_cube[1] - cy,
                    )
                    <= SHARED_CUBE_MERGE_MM
                    and self._robot_id
                    and str(sender_id) < self._robot_id
                ):
                    self._conflict_yield_cube = self._active_target_cube
                    yielded_cube = self._active_target_cube

            # 2. 相手から余剰キューブが共有され、自機が空いていれば回収を引き受ける
            if (
                not skipped_by_goal
                and self._is_idle
                and self._assigned_cube is None
                and self._goal_mm is not None
                and isinstance(raw_pending_cubes, list)
                and raw_pending_cubes
            ):
                candidates = []
                for item in raw_pending_cubes:
                    if not isinstance(item, list) or len(item) != 2:
                        continue
                    pt = (float(item[0]), float(item[1]))
                    if not self.is_inside_drive_area(pt, allow_near_edge=True):
                        continue
                    if (
                        math.hypot(pt[0] - self._goal_mm[0], pt[1] - self._goal_mm[1])
                        <= GOAL_CUBE_IGNORE_MM
                    ):
                        continue
                    if any(
                        math.hypot(pt[0] - fp[0], pt[1] - fp[1]) <= SHARED_CUBE_MERGE_MM
                        for fp in self._local_failed_cubes
                    ):
                        continue
                    candidates.append(pt)

                if candidates:
                    if self._robot_pos is not None:
                        accepted_cube = min(
                            candidates,
                            key=lambda p: math.hypot(
                                p[0] - self._robot_pos[0], p[1] - self._robot_pos[1]
                            ),
                        )
                    else:
                        accepted_cube = candidates[0]
                    self._assigned_cube = accepted_cube
                    self._active_target_cube = accepted_cube
                    self._is_idle = False
                    self._shared_cubes = [
                        (pt, exp)
                        for pt, exp in self._shared_cubes
                        if math.hypot(
                            pt[0] - accepted_cube[0], pt[1] - accepted_cube[1]
                        )
                        > SHARED_CUBE_MERGE_MM
                    ]

            if not skipped_by_goal:
                peer_is_shorter = (
                    isinstance(peer_best_len, (int, float))
                    and peer_best_len > 0
                    and (
                        self._best_length_mm is None
                        or peer_best_len < self._best_length_mm
                    )
                )
                blend = 1.0 if peer_is_shorter else 0.9

                for item in peer_cells:
                    if not isinstance(item, list) or len(item) != 3:
                        continue
                    gx, gy, val = int(item[0]), int(item[1]), float(item[2])
                    if val <= 0:
                        continue
                    cell = (gx, gy)
                    if cell in self._blocked:
                        continue

                    for layer_name in ("goal", "home"):
                        layer = self._layers.setdefault(layer_name, {})
                        current = layer.get(cell, 0.0)
                        updated = min(MAX_PHEROMONE, max(current, val * blend))
                        layer[cell] = updated
                    merged_count += 1

                if (
                    peer_is_shorter
                    and isinstance(peer_best_path, list)
                    and len(peer_best_path) >= 2
                ):
                    self._best_length_mm = float(peer_best_len)
                    self._best_path_cells = [
                        (int(p[0]), int(p[1]))
                        for p in peer_best_path
                        if isinstance(p, list) and len(p) == 2
                    ]
                    improved_best = True

        if accepted_cube is not None:
            print(
                f"📨 [{sender_id}] からキューブ回収を引き受けました: "
                f"X={accepted_cube[0]:.0f}mm, Y={accepted_cube[1]:.0f}mm"
            )
        if peer_took_cube is not None:
            print(
                f"🤝 [{sender_id}] が共有キューブ "
                f"(X={peer_took_cube[0]:.0f}mm, Y={peer_took_cube[1]:.0f}mm) を引き受けました。"
            )
        if yielded_cube is not None:
            print(
                f"↪️ [{sender_id}] と同じキューブを狙っていたため譲ります。"
            )

        if skipped_by_goal:
            print(
                f"ℹ️ [{sender_id}] は別ゴールのためフェロモン統合をスキップしました"
                + (f"（障害物ポーン {len(peer_pawns)}個のみ共有）" if peer_pawns else "")
            )
        elif merged_count > 0 or peer_pawns:
            msg = f"🧬 [{sender_id}] からフェロモン {merged_count}マス統合"
            if improved_best and peer_best_len is not None:
                msg += f"（最短更新: {peer_best_len / 10:.1f}cm）"
            if peer_pawns:
                msg += f" / 障害物ポーン {len(peer_pawns)}個"
            print(msg)
        return merged_count, peer_pawns

    # ---------------------------------------------------------
    # 描画スナップショット・JSON保存/読込
    # ---------------------------------------------------------
    def snapshot(self):
        with self._lock:
            self._evaporate_locked()
            return {
                "cell_size_mm": self.cell_size_mm,
                "start_mm": self._start_mm,
                "goal_mm": self._goal_mm,
                "goal_cells": dict(self._layers.get("goal", {})),
                "blocked_cells": list(self._blocked.keys()),
                "best_length_mm": self._best_length_mm,
                "best_path_cells": list(self._best_path_cells),
            }

    def save_json(self, pawns=()):
        data = self.export_packet_data(pawns=pawns, max_cells=500)
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.save_path.with_suffix(".tmp")
        try:
            tmp.write_text(
                json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            tmp.replace(self.save_path)
            print(f"💾 フェロモンマップを保存しました: {self.save_path}")
        finally:
            tmp.unlink(missing_ok=True)

    def load_json(self):
        if not self.save_path.is_file():
            return False
        try:
            data = json.loads(self.save_path.read_text(encoding="utf-8"))
            count, _ = self.merge_packet_data(data, sender_id="SavedFile")
            return count > 0
        except Exception as exc:
            print(f"⚠️ 保存済みフェロモンの読み込み失敗: {exc}")
            return False
