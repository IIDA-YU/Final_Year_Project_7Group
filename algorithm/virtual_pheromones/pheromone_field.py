"""学習マップ上で仮想フェロモン（最短経路・揮発・P2P共有）を管理する。"""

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


class PheromoneField:
    """2Dグリッド上でスタート↔ゴール間の最短経路フェロモンを管理する。"""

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
        self._start_mm = (float(start_mm[0]), float(start_mm[1]))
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

        if load_existing:
            self.load_json()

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
        """高濃度フェロモン・最短経路・確定ポーン座標を通信用辞書へ出力する。"""
        with self._lock:
            self._evaporate_locked()
            goal_layer = self._layers.get("goal", {})
            top_cells = sorted(
                goal_layer.items(), key=lambda item: item[1], reverse=True
            )[:max_cells]

            return {
                "type": "pheromone_sync",
                "cell_mm": self.cell_size_mm,
                "start": [round(self._start_mm[0], 1), round(self._start_mm[1], 1)],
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
            }

    def merge_packet_data(self, extra_data, sender_id="Peer"):
        """
        相手機体から受信したフェロモン情報を統合する。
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

        peer_pawns = []
        for item in raw_pawns:
            if isinstance(item, list) and len(item) == 2:
                px, py = float(item[0]), float(item[1])
                peer_pawns.append((px, py))
                self.mark_obstacle(px, py)

        merged_count = 0
        improved_best = False
        skipped_by_goal = False

        with self._lock:
            self._evaporate_locked()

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