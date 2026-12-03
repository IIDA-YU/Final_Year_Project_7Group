"""実走行用に学習マップを読み込み、画面に表示する走行軌跡・ポーン・キューブを記録する。"""

from dataclasses import dataclass
from math import atan2, degrees, dist, radians
from threading import Lock
from typing import TYPE_CHECKING

from PIL.Image import Image

from algorithm.mapping.drive_limits import TableArea, heading_vector
from algorithm.mapping.table_bounds import TableBounds
from data.roaming_map_files import (
    SENSOR_FORWARD_MM,
    TRAIL_INTERVAL_MM,
    number,
    parse_map,
    read_map_json,
)

if TYPE_CHECKING:
    from camera.pawn_detection import CameraPose

POWER_CUBE_SIDE_MM = 44.0
# 同じポーンを別角度・別時刻で検知したときの誤差を吸収する統合半径
PAWN_MERGE_DISTANCE_MM = 75.0


@dataclass(frozen=True)
class CubeFrame:
    received_at: float
    size: tuple[int, int]
    boxes: tuple[tuple[float, float, float, float], ...]
    pitch_rad: float
    body_pitch_rad: float
    image: Image
    camera_pose: "CameraPose | None" = None


class DriveMap:
    def __init__(self, path):
        self.path = path
        data = read_map_json(path)
        saved = parse_map(data)
        self.start_position = saved.trail[0]
        self.start_heading = _start_heading(data, saved.trail)

        if len(saved.segments) != 4:
            raise ValueError("机の4辺がそろったマップが必要です。1. マッピングで記録してください。")
        angle = number(data["table_bounds"].get("angle_deg"), "机の角度")
        self.table = TableArea.from_map(saved, angle)
        self._bounds = TableBounds(tuple(saved.segments), saved.axis_u_mm, saved.axis_v_mm, angle)

        self.sensor_forward_mm = number(data.get("sensor_forward_mm", SENSOR_FORWARD_MM), "センサーの位置")
        if self.sensor_forward_mm <= 0:
            raise ValueError("センサーの位置は正の数で指定してください。")

        self._lock = Lock()
        self._edges = saved.edges
        self._trail = []
        self._pawns = []
        self._pawn_counts = []
        self._pose = None
        self._paused = False
        self._cube_points = {}
        self._route_claimed = False
        self._camera_on = False
        self._cube_frame = None
        self._status = "Click the map to set Goal and start"

    def set_cube_point(self, name, point):
        with self._lock:
            if self._route_claimed:
                return f"{name} cube is locked for this run"
            clearance = min(self.table.clearances(point))
            if clearance <= 0:
                return "Select a point inside the table"
            if name == "Goal" and clearance <= POWER_CUBE_SIDE_MM / 2 ** 0.5:
                return "Select a Goal farther from the table edge"
            self._cube_points[name] = (float(point[0]), float(point[1]))
            return None

    def set_detected_cube(self, point):
        """自律探索で見つけたキューブ位置をマップ表示用に記録する。"""
        with self._lock:
            self._cube_points["Start"] = (float(point[0]), float(point[1]))

    def clear_cube_point(self, name):
        with self._lock:
            self._cube_points.pop(name, None)

    def get_cube_points(self):
        with self._lock:
            return self._cube_points.copy()

    def lock_route(self):
        with self._lock:
            self._route_claimed = True

    def unlock_route(self):
        with self._lock:
            self._route_claimed = False

    def cube_display(self):
        with self._lock:
            return self._cube_points.copy(), self._status

    def set_status(self, status):
        with self._lock:
            self._status = status

    def set_camera_on(self, enabled):
        with self._lock:
            self._camera_on = enabled
            self._cube_frame = None

    def record_cube_frame(self, frame):
        with self._lock:
            if self._camera_on:
                self._cube_frame = frame

    def cube_frame(self):
        with self._lock:
            return self._camera_on, self._cube_frame

    def claim_route(self):
        with self._lock:
            if self._camera_on and self._cube_frame is not None and {"Start", "Goal"} <= self._cube_points.keys():
                self._route_claimed = True
                return self._cube_points["Start"], self._cube_points["Goal"]
            return None

    def correct_start(self, point):
        with self._lock:
            if not self._camera_on:
                raise RuntimeError("カメラがOFFになりました。")
            self._cube_points["Start"] = point
            self._status = "Start cube updated"

    def sensor_position(self, position, heading):
        x, y = position
        dx, dy = heading_vector(heading)
        return (x + self.sensor_forward_mm * dx, y + self.sensor_forward_mm * dy)

    def record_cliff(self, position, heading):
        """実走行中の検知点をマップ画面に表示する。"""
        edge = self.sensor_position(position, heading)
        with self._lock:
            self._edges.append(edge)

    def record_pose(self, position, heading):
        with self._lock:
            self._pose = (*position, radians(heading))
            if not self._trail or dist(position, self._trail[-1]) >= TRAIL_INTERVAL_MM:
                self._trail.append(position)

    def record_pawns(self, positions):
        """確定した駒の位置を記録する（75mm以内は同一駒として平均統合）。"""
        with self._lock:
            for point in positions:
                px, py = float(point[0]), float(point[1])
                nearest_idx = None
                nearest_d = PAWN_MERGE_DISTANCE_MM
                for idx, known in enumerate(self._pawns):
                    d = dist((px, py), known)
                    if d <= nearest_d:
                        nearest_d = d
                        nearest_idx = idx

                if nearest_idx is not None:
                    count = min(self._pawn_counts[nearest_idx] + 1, 6)
                    kx, ky = self._pawns[nearest_idx]
                    self._pawns[nearest_idx] = (
                        kx + (px - kx) / count,
                        ky + (py - ky) / count,
                    )
                    self._pawn_counts[nearest_idx] = count
                else:
                    self._pawns.append((px, py))
                    self._pawn_counts.append(1)

    def pawn_positions(self):
        with self._lock:
            return tuple(self._pawns)

    def pause(self):
        with self._lock:
            self._paused = True

    def snapshot(self):
        with self._lock:
            trail = self._trail.copy()
            if self._pose is not None and trail[-1] != self._pose[:2]:
                trail.append(self._pose[:2])
            return trail, self._edges.copy(), self._pose, self._paused

    def table_bounds(self):
        return self._bounds


def _start_heading(data, trail):
    if "start_heading_deg" in data:
        return number(data["start_heading_deg"], "開始時の方位")

    # 以前の記録では、探索の最初の直進から方位を求める。
    start_x, start_y = trail[0]
    for point in trail[1:]:
        if dist(trail[0], point) >= TRAIL_INTERVAL_MM:
            return degrees(atan2(point[1] - start_y, point[0] - start_x))
    raise ValueError("開始時の方位が分かりません。1. マッピングで記録してください。")
