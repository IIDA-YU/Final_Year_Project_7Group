"""走行マップ（マッピング・キューブ運搬・自律探索フェロモン統合）をOpenCVウィンドウに描画する。"""

from math import cos, radians, sin
from time import monotonic

import cv2
import numpy as np

from algorithm.mapping.drive_limits import rotate_point
from algorithm.mapping.drive_map import POWER_CUBE_SIDE_MM


WINDOW_NAME = "Cozmo Map"
WIDTH = 900
PLOT_TOP, PLOT_BOTTOM = 50, 480
HEIGHT = PLOT_BOTTOM + 96
PHEROMONE_HEIGHT = PLOT_BOTTOM + 106
CUBE_HEIGHT = PLOT_BOTTOM + 170
INTEGRATED_HEIGHT = PLOT_BOTTOM + 180
REFRESH_SECONDS = 0.1
RECENT_POINTS = 35

# 配色（OpenCVのBGR順）
PANEL_BG = (28, 26, 22)
PANEL_BORDER = (68, 64, 56)
PLOT_OUTSIDE = (18, 17, 14)
TABLE_FILL = (40, 38, 32)
GRID = (54, 50, 42)
TRAIL = (135, 130, 72)
RECENT_TRAIL = (240, 225, 75)
EDGE = (80, 105, 255)
BOUNDARY = (75, 215, 250)
ROBOT = (135, 250, 160)
PAWN = (75, 185, 255)
BEST_PATH_COLOR = (255, 125, 255)
TEXT = (232, 234, 236)
TEXT_MUTED = (162, 166, 170)

CUBE_BUTTONS = {
    "Start": ((20, PLOT_BOTTOM + 96, WIDTH // 2 - 10, PLOT_BOTTOM + 134), (255, 195, 115)),
    "Goal": ((WIDTH // 2 + 10, PLOT_BOTTOM + 96, WIDTH - 20, PLOT_BOTTOM + 134), (215, 140, 255)),
}
INTEGRATED_CUBE_BUTTONS = {
    "Goal": ((20, PLOT_BOTTOM + 100, WIDTH - 20, PLOT_BOTTOM + 138), (215, 140, 255)),
}
CUBE_COLORS = {
    "Start": (255, 195, 115),
    "Goal": (215, 140, 255),
}


class MapWindow:
    def __init__(
        self,
        map_data,
        camera_window_name,
        camera_width,
        *,
        pheromone_field=None,
    ):
        self.map_data = map_data
        self.pheromone_field = pheromone_field
        self.has_cubes = hasattr(map_data, "cube_display")
        self.pawn_positions = getattr(map_data, "pawn_positions", None)
        self.last_refresh = None
        self.cube_points = {}
        self.pending_cube = None
        self.projection = None
        self.click_error = None

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(camera_window_name, 24, 60)
        cv2.moveWindow(WINDOW_NAME, 24 + camera_width + 28, 60)
        if self.has_cubes or self.pheromone_field is not None:
            cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
        self.refresh()

    def _active_buttons(self):
        return (
            INTEGRATED_CUBE_BUTTONS
            if self.pheromone_field is not None
            else CUBE_BUTTONS
        )

    def _on_mouse(self, event, x, y, flags, user_data):
        if event != cv2.EVENT_LBUTTONUP:
            return

        if self.has_cubes:
            for name, ((left, top, right, bottom), _) in self._active_buttons().items():
                if left <= x <= right and top <= y <= bottom:
                    self.click_error = None
                    self.pending_cube = None if self.pending_cube == name else name
                    self.last_refresh = None
                    return

        if self.projection and 0 <= x < WIDTH and PLOT_TOP <= y <= PLOT_BOTTOM:
            origin_x, origin_y, scale, view_angle_deg = self.projection
            if scale <= 0:
                return
            rx = (x - origin_x) / scale
            ry = (origin_y - y) / scale
            point = rotate_point((rx, ry), view_angle_deg)

            if self.pending_cube:
                self._assign_point(self.pending_cube, point)
                self.pending_cube = None
                self.last_refresh = None
                return

            # モード3ではマップ左クリックだけで直接 Goal を指定できる
            if self.pheromone_field is not None:
                self._assign_point("Goal", point)
                self.last_refresh = None

    def _assign_point(self, name, point):
        if hasattr(self.map_data, "set_cube_point"):
            err = self.map_data.set_cube_point(name, point)
            self.click_error = err
            if err is not None:
                return
        else:
            self.cube_points[name] = point

        if self.pheromone_field is not None and name == "Goal":
            self.pheromone_field.set_goal(
                *point, allow_near_edge=True, trigger_resume=False
            )

    def is_open(self):
        try:
            return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def refresh(self):
        now = monotonic()
        if self.last_refresh is not None and now - self.last_refresh < REFRESH_SECONDS:
            return
        trail, edges, pose, paused = self.map_data.snapshot()
        bounds = self.map_data.table_bounds()
        pawns = None if self.pawn_positions is None else self.pawn_positions()
        pheromone_snap = (
            None
            if self.pheromone_field is None
            else self.pheromone_field.snapshot()
        )
        cube_points, status = (
            self.map_data.cube_display()
            if self.has_cubes
            else (self.cube_points, None)
        )

        image, self.projection = _render_map(
            trail,
            edges,
            pose,
            paused,
            bounds,
            pawns=pawns,
            pheromone_snap=pheromone_snap,
            cube_points=cube_points if self.has_cubes else None,
            pending_cube=self.pending_cube,
            status=self.click_error or status,
            buttons=self._active_buttons(),
        )
        cv2.imshow(WINDOW_NAME, image)
        self.last_refresh = now


def draw_map(trail, edges, pose, paused, bounds=None, *, pawns=None, pheromone_snap=None):
    image, _ = _render_map(
        trail,
        edges,
        pose,
        paused,
        bounds,
        pawns=pawns,
        pheromone_snap=pheromone_snap,
    )
    return image


def _compute_view_angle(bounds):
    """机の推定辺に合わせて画面を水平化し、長辺を横向きにする。"""
    if bounds is None or bounds.angle_deg is None:
        return 0.0
    angle = float(bounds.angle_deg)
    if (
        bounds.axis_u_mm is not None
        and bounds.axis_v_mm is not None
        and bounds.axis_v_mm > bounds.axis_u_mm
    ):
        return angle + 90.0
    return angle


def _compute_projection(points, view_angle_deg):
    if not points:
        points = [(0.0, 0.0)]
    rotated = [rotate_point(point, -view_angle_deg) for point in points]
    xs, ys = zip(*rotated)
    center_x = (min(xs) + max(xs)) / 2
    center_y = (min(ys) + max(ys)) / 2
    span_x = max(300.0, max(xs) - min(xs) + 90.0)
    span_y = max(300.0, max(ys) - min(ys) + 90.0)
    scale = min((WIDTH - 56) / span_x, (PLOT_BOTTOM - PLOT_TOP - 44) / span_y)
    origin_x = WIDTH / 2 - center_x * scale
    origin_y = (PLOT_TOP + PLOT_BOTTOM) / 2 + center_y * scale
    return origin_x, origin_y, scale, view_angle_deg


def _render_map(
    trail,
    edges,
    pose,
    paused,
    bounds=None,
    *,
    pawns=None,
    pheromone_snap=None,
    cube_points=None,
    pending_cube=None,
    status=None,
    buttons=CUBE_BUTTONS,
):
    has_pheromone = pheromone_snap is not None
    has_cubes = cube_points is not None
    if has_pheromone and has_cubes:
        canvas_height = INTEGRATED_HEIGHT
    elif has_cubes:
        canvas_height = CUBE_HEIGHT
    elif has_pheromone:
        canvas_height = PHEROMONE_HEIGHT
    else:
        canvas_height = HEIGHT

    image = np.full((canvas_height, WIDTH, 3), PLOT_OUTSIDE, dtype=np.uint8)
    segments = () if bounds is None else bounds.segments_mm
    endpoints = [point for segment in segments for point in segment]
    points = list(trail) + list(edges) + endpoints
    if has_cubes:
        points.extend(cube_points.values())
    if has_pheromone:
        if pheromone_snap["start_mm"] is not None:
            points.append(pheromone_snap["start_mm"])
        if pheromone_snap["goal_mm"] is not None:
            points.append(pheromone_snap["goal_mm"])

    view_angle_deg = _compute_view_angle(bounds)
    origin_x, origin_y, scale, view_angle_deg = _compute_projection(
        points, view_angle_deg
    )

    def to_pixel(point):
        rx, ry = rotate_point(point, -view_angle_deg)
        return round(origin_x + rx * scale), round(origin_y - ry * scale)

    # 1. 机の領域を内側だけ明るく塗り分けて走行エリアを明確化
    if len(segments) == 4:
        corners = np.array([to_pixel(p) for p in endpoints], dtype=np.int32)
        hull = cv2.convexHull(corners)
        cv2.fillConvexPoly(image, hull, TABLE_FILL, cv2.LINE_AA)

    # 2. 10cm方眼グリッド
    _draw_grid(image, to_pixel((0.0, 0.0)), round(100 * scale))

    # 3. フェロモンヒートマップ（半透明合成でグリッドを潰さない）
    if has_pheromone:
        cell_mm = pheromone_snap["cell_size_mm"]
        half_px = max(3, int(round(cell_mm * scale * 0.44)))
        goal_cells = pheromone_snap["goal_cells"]
        if goal_cells:
            max_val = max(max(goal_cells.values()), 5.0)
            overlay = image.copy()
            for (gx, gy), val in goal_cells.items():
                cx, cy = to_pixel((gx * cell_mm, gy * cell_mm))
                if not (PLOT_TOP <= cy <= PLOT_BOTTOM):
                    continue
                ratio = min(1.0, val / max_val)
                color = _pheromone_color(ratio)
                cv2.rectangle(
                    overlay,
                    (cx - half_px, cy - half_px),
                    (cx + half_px, cy + half_px),
                    color,
                    -1,
                )
            cv2.addWeighted(overlay, 0.58, image, 0.42, 0, image)

    # 4. 机の境界線と段差検知点（モード3では×を控えめサイズにして視認性を確保）
    for start, end in segments:
        cv2.line(image, to_pixel(start), to_pixel(end), BOUNDARY, 3, cv2.LINE_AA)

    edge_size = 10 if has_pheromone else 15
    edge_thick = 1 if has_pheromone else 2
    for edge in edges:
        cv2.drawMarker(
            image, to_pixel(edge), EDGE, cv2.MARKER_TILTED_CROSS, edge_size, edge_thick
        )

    # 5. 走行軌跡
    pixels = [to_pixel(point) for point in trail]
    _draw_trail(image, pixels, TRAIL, 2)
    _draw_trail(image, pixels[-RECENT_POINTS:], RECENT_TRAIL, 3)
    if pixels:
        cv2.circle(image, pixels[0], 6, PLOT_OUTSIDE, -1, cv2.LINE_AA)
        cv2.circle(image, pixels[0], 6, TEXT, 2, cv2.LINE_AA)

    # 6. 最短経路ライン（縁取り付きでヒートマップ上でもくっきり表示）
    if has_pheromone:
        cell_mm = pheromone_snap["cell_size_mm"]
        best_cells = pheromone_snap.get("best_path_cells", [])
        if len(best_cells) >= 2:
            best_pixels = [
                to_pixel((gx * cell_mm, gy * cell_mm)) for gx, gy in best_cells
            ]
            _draw_trail(image, best_pixels, PLOT_OUTSIDE, 6)
            _draw_trail(image, best_pixels, BEST_PATH_COLOR, 3)

    # 7. キューブ（S: 発見位置 / G: ゴール）
    if has_cubes:
        for name in ("Start", "Goal"):
            if name in cube_points:
                color = CUBE_COLORS[name]
                x, y = cube_points[name]
                half_side = POWER_CUBE_SIDE_MM / 2
                left_px, top_px = to_pixel((x - half_side, y + half_side))
                right_px, bottom_px = to_pixel((x + half_side, y - half_side))
                # 見やすさのため最小サイズを24px確保
                cx, cy = to_pixel((x, y))
                half_draw = max(12, (right_px - left_px) // 2)
                c1 = (cx - half_draw, cy - half_draw)
                c2 = (cx + half_draw, cy + half_draw)
                cv2.rectangle(image, (c1[0] - 2, c1[1] - 2), (c2[0] + 2, c2[1] + 2), PLOT_OUTSIDE, -1)
                cv2.rectangle(image, c1, c2, color, cv2.FILLED)
                cv2.rectangle(image, c1, c2, TEXT, 1, cv2.LINE_AA)
                label_char = name[0]
                (tw, th), _ = cv2.getTextSize(
                    label_char, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2
                )
                cv2.putText(
                    image,
                    label_char,
                    (cx - tw // 2, cy + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    PLOT_OUTSIDE,
                    2,
                    cv2.LINE_AA,
                )

    # 8. ポーン障害物
    for pawn in pawns or ():
        _draw_pawn(image, to_pixel(pawn), pawn)

    # 9. ロボット現在地（Cozmo）
    if pose is not None:
        x, y, heading = pose
        start_x, start_y = to_pixel((x, y))
        arrow_end = (
            start_x + round(28 * cos(heading)),
            start_y - round(28 * sin(heading)),
        )
        # 黒縁取りのあとに明るい緑を描き、軌跡やフェロモンの上でも見失わないようにする
        cv2.circle(image, (start_x, start_y), 10, PLOT_OUTSIDE, -1, cv2.LINE_AA)
        cv2.arrowedLine(
            image, (start_x, start_y), arrow_end, PLOT_OUTSIDE, 6, cv2.LINE_AA, tipLength=0.35
        )
        cv2.circle(image, (start_x, start_y), 7, ROBOT, -1, cv2.LINE_AA)
        cv2.arrowedLine(
            image, (start_x, start_y), arrow_end, ROBOT, 3, cv2.LINE_AA, tipLength=0.35
        )

    # 10. マップ内オーバーレイ（スケールバー・フェロモン濃淡バー）
    _draw_scale_bar(image, scale)
    if has_pheromone:
        _draw_pheromone_bar(image)

    if pose is None:
        wait_text = "Waiting for robot position..."
        (wait_w, wait_h), _ = cv2.getTextSize(
            wait_text, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 1
        )
        wx = (WIDTH - wait_w) // 2
        wy = (PLOT_TOP + PLOT_BOTTOM + wait_h) // 2
        cv2.rectangle(
            image, (wx - 16, wy - wait_h - 12), (wx + wait_w + 16, wy + 12), PANEL_BG, -1
        )
        cv2.rectangle(
            image, (wx - 16, wy - wait_h - 12), (wx + wait_w + 16, wy + 12), PANEL_BORDER, 1
        )
        _text(image, wait_text, (wx, wy), TEXT, 0.60)

    # 11. 上下パネルを塗り直してマップ要素のはみ出しを完全にクリップ
    image[:PLOT_TOP] = PANEL_BG
    image[PLOT_BOTTOM + 1 :] = PANEL_BG
    cv2.line(image, (0, PLOT_TOP - 1), (WIDTH - 1, PLOT_TOP - 1), PANEL_BORDER, 1)
    cv2.line(image, (0, PLOT_BOTTOM + 1), (WIDTH - 1, PLOT_BOTTOM + 1), PANEL_BORDER, 1)

    # ヘッダータイトル＋状態バッジ
    if has_pheromone and has_cubes:
        title = "Cozmo Auto-Search + Cube Map"
    elif has_pheromone:
        title = "Cozmo Pheromone Map"
    elif has_cubes:
        title = "Cozmo Cube Delivery Map"
    else:
        title = "Cozmo Map"
    cv2.putText(
        image, title, (20, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.70, TEXT, 2, cv2.LINE_AA
    )

    if paused:
        _draw_badge(image, "PAUSED", (140, 145, 155))
    elif pose is None:
        _draw_badge(image, "WAITING", (80, 190, 245))
    else:
        _draw_badge(image, "LIVE", ROBOT)

    # 12. 下部ボタン
    if has_cubes:
        for name, ((left, top, right, bottom), color) in buttons.items():
            active = name == pending_cube
            if active:
                cv2.rectangle(image, (left, top), (right, bottom), color, cv2.FILLED)
            else:
                cv2.rectangle(image, (left, top), (right, bottom), (38, 35, 30), cv2.FILLED)
                cv2.rectangle(image, (left, top), (right, bottom), color, 2)
            label = f"{name} cube" + ("  [set]" if name in cube_points else "")
            if has_pheromone and name == "Goal":
                label = "Set Goal (or L-Click map)" + (
                    "  [set]" if name in cube_points else ""
                )
            _text(
                image,
                label,
                (left + 16, top + 25),
                PLOT_OUTSIDE if active else color,
                0.55,
                thickness=2 if active else 1,
            )

    # 13. 下部テキスト（寸法・アイコン付き凡例・操作説明・ステータス）
    if has_pheromone:
        best_len = pheromone_snap.get("best_length_mm")
        status_text = (
            f"{_size_label(bounds)}   |   Shortest path: {best_len / 10:.1f} cm"
            if best_len is not None
            else _size_label(bounds)
        )
        _text(image, status_text, (20, PLOT_BOTTOM + 28), TEXT, 0.56)

        y_leg = PLOT_BOTTOM + 56
        _draw_legend_box(image, 20, y_leg, (55, 175, 255), "Pheromone")
        _draw_legend_line(image, 142, y_leg, BEST_PATH_COLOR, "Best")
        _draw_legend_box(image, 218, y_leg, CUBE_COLORS["Start"], "S:Found")
        _draw_legend_box(image, 326, y_leg, CUBE_COLORS["Goal"], "G:Goal")
        _draw_legend_dot(image, 424, y_leg, PAWN, "Pawn")
        _draw_legend_dot(image, 508, y_leg, ROBOT, "Cozmo")
        _draw_legend_line(image, 600, y_leg, RECENT_TRAIL, "Trail")

        _text(
            image,
            "L-Click: Goal   |   H: Home   |   X: Clear   |   C: Cam",
            (20, PLOT_BOTTOM + 84),
            TEXT_MUTED,
            0.48,
        )
        if has_cubes:
            hint = (
                "Click the map to place Goal"
                if pending_cube
                else (status or "Roaming: auto-finds cubes and delivers to Goal")
            )
            dot_color = CUBE_COLORS["Goal"] if pending_cube else ROBOT
            cv2.circle(image, (26, PLOT_BOTTOM + 157), 4, dot_color, -1, cv2.LINE_AA)
            _text(image, hint, (38, PLOT_BOTTOM + 162), TEXT, 0.50)
    else:
        _text(image, _size_label(bounds), (20, PLOT_BOTTOM + 28), TEXT, 0.58)

        y_leg = PLOT_BOTTOM + 56
        _draw_legend_line(image, 20, y_leg, RECENT_TRAIL, "Trail")
        _draw_legend_cross(image, 108, y_leg, EDGE, "Edge hit")
        _draw_legend_line(image, 224, y_leg, BOUNDARY, "Table edge")
        _draw_legend_dot(image, 362, y_leg, ROBOT, "Cozmo")
        cv2.circle(image, (462, y_leg - 5), 5, TEXT, 2, cv2.LINE_AA)
        _text(image, "Start", (474, y_leg), TEXT, 0.50)

        _text(
            image,
            "Circle: start of trail",
            (20, PLOT_BOTTOM + 82),
            TEXT_MUTED,
            0.48,
        )
        if has_cubes:
            hint = (
                f"Click the map to place the {pending_cube.lower()} marker"
                if pending_cube
                else (status or "Select a cube, then click the map")
            )
            cv2.circle(image, (26, PLOT_BOTTOM + 153), 4, ROBOT, -1, cv2.LINE_AA)
            _text(image, hint, (38, PLOT_BOTTOM + 158), TEXT, 0.50)

    return image, (origin_x, origin_y, scale, view_angle_deg)


def _pheromone_color(ratio):
    """フェロモン濃度 0.0〜1.0 を視認性の高い暖色グラデーション（BGR）に変換する。"""
    ratio = max(0.0, min(1.0, ratio))
    b = int(35 * (1.0 - ratio) + 40 * ratio)
    g = int(85 + 145 * ratio)
    r = int(140 + 115 * ratio)
    return (b, g, r)


def _draw_badge(image, label, color):
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    right = WIDTH - 20
    left = right - tw - 24
    top = 12
    bottom = 38
    cv2.rectangle(image, (left, top), (right, bottom), (38, 36, 31), cv2.FILLED)
    cv2.rectangle(image, (left, top), (right, bottom), color, 1, cv2.LINE_AA)
    cv2.circle(image, (left + 10, (top + bottom) // 2), 4, color, -1, cv2.LINE_AA)
    _text(image, label, (left + 18, bottom - 8), color, 0.48)


def _draw_scale_bar(image, scale):
    """マップ右下に実寸スケールバーを描画する。"""
    if scale <= 0:
        return
    chosen_mm = 100
    for mm in (50, 100, 200, 500):
        px = mm * scale
        if 48 <= px <= 140:
            chosen_mm = mm
            break
    bar_px = max(24, int(round(chosen_mm * scale)))
    label = f"{chosen_mm // 10} cm"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)

    right = WIDTH - 16
    left = right - bar_px
    y = PLOT_BOTTOM - 16
    pad_left = min(left, right - tw) - 8
    cv2.rectangle(image, (pad_left, y - th - 12), (right + 8, y + 8), PANEL_BG, -1)
    cv2.rectangle(image, (pad_left, y - th - 12), (right + 8, y + 8), PANEL_BORDER, 1)
    cv2.line(image, (left, y), (right, y), TEXT, 2)
    cv2.line(image, (left, y - 5), (left, y + 2), TEXT, 2)
    cv2.line(image, (right, y - 5), (right, y + 2), TEXT, 2)
    _text(image, label, ((left + right - tw) // 2, y - 6), TEXT, 0.44)


def _draw_pheromone_bar(image):
    """マップ左下にフェロモン濃淡の凡例バーを描画する。"""
    x0, y0 = 16, PLOT_BOTTOM - 26
    bar_w, bar_h = 84, 10
    cv2.rectangle(image, (x0 - 6, y0 - 16), (x0 + bar_w + 54, y0 + bar_h + 6), PANEL_BG, -1)
    cv2.rectangle(image, (x0 - 6, y0 - 16), (x0 + bar_w + 54, y0 + bar_h + 6), PANEL_BORDER, 1)
    _text(image, "Pheromone", (x0, y0 - 4), TEXT_MUTED, 0.38)
    for i in range(bar_w):
        ratio = i / max(1, bar_w - 1)
        cv2.line(image, (x0 + i, y0), (x0 + i, y0 + bar_h), _pheromone_color(ratio), 1)
    cv2.rectangle(image, (x0, y0), (x0 + bar_w, y0 + bar_h), PANEL_BORDER, 1)
    _text(image, "High", (x0 + bar_w + 6, y0 + bar_h), TEXT_MUTED, 0.38)


def _draw_legend_box(image, x, y, color, label):
    cv2.rectangle(image, (x, y - 12), (x + 12, y), color, cv2.FILLED)
    cv2.rectangle(image, (x, y - 12), (x + 12, y), TEXT, 1)
    _text(image, label, (x + 18, y), color, 0.50)


def _draw_legend_line(image, x, y, color, label):
    cv2.line(image, (x, y - 6), (x + 16, y - 6), color, 3, cv2.LINE_AA)
    _text(image, label, (x + 22, y), color, 0.50)


def _draw_legend_dot(image, x, y, color, label):
    cv2.circle(image, (x + 6, y - 6), 5, color, -1, cv2.LINE_AA)
    _text(image, label, (x + 18, y), color, 0.50)


def _draw_legend_cross(image, x, y, color, label):
    cv2.drawMarker(image, (x + 6, y - 6), color, cv2.MARKER_TILTED_CROSS, 10, 2)
    _text(image, label, (x + 18, y), color, 0.50)


def _draw_pawn(image, pixel, position):
    x, y = pixel
    body = np.array(
        [
            (x - 9, y - 5),
            (x - 9, y - 10),
            (x - 4, y - 11),
            (x - 2, y - 18),
            (x + 2, y - 18),
            (x + 4, y - 11),
            (x + 9, y - 10),
            (x + 9, y - 5),
        ],
        dtype=np.int32,
    )
    cv2.polylines(image, [body], True, PLOT_OUTSIDE, 4, cv2.LINE_AA)
    cv2.fillPoly(image, [body], PAWN, cv2.LINE_AA)
    cv2.circle(image, (x, y - 21), 7, PLOT_OUTSIDE, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y - 21), 5, PAWN, -1, cv2.LINE_AA)
    cv2.circle(image, pixel, 5, PLOT_OUTSIDE, -1, cv2.LINE_AA)
    cv2.circle(image, pixel, 3, PAWN, -1, cv2.LINE_AA)

    label = f"({position[0] / 10:.1f}, {position[1] / 10:.1f})"
    (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    label_x = x + 13 if x + 13 + label_width < WIDTH - 8 else x - 13 - label_width
    cv2.putText(
        image,
        label,
        (label_x, y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        PLOT_OUTSIDE,
        3,
        cv2.LINE_AA,
    )
    _text(image, label, (label_x, y - 6), PAWN, 0.45)


def _size_label(bounds):
    if bounds is None:
        return "Fitted edges: 0/4"
    sizes = [size for size in (bounds.axis_u_mm, bounds.axis_v_mm) if size is not None]
    if len(sizes) == 2:
        long_side, short_side = sorted(sizes, reverse=True)
        return f"Table: {long_side / 10:.1f} x {short_side / 10:.1f} cm"
    count = len(bounds.segments_mm)
    if sizes:
        return f"Span: {sizes[0] / 10:.1f} cm ({count}/4 edges)"
    return f"Fitted edges: {count}/4"


def _draw_grid(image, origin, spacing):
    if spacing < 20:
        return
    origin_x, origin_y = origin
    for x in range(origin_x % spacing, WIDTH, spacing):
        cv2.line(image, (x, PLOT_TOP), (x, PLOT_BOTTOM), GRID)
    first_y = PLOT_TOP + (origin_y - PLOT_TOP) % spacing
    for y in range(first_y, PLOT_BOTTOM + 1, spacing):
        cv2.line(image, (0, y), (WIDTH - 1, y), GRID)


def _draw_trail(image, pixels, color, thickness):
    if len(pixels) >= 2:
        line = np.array(pixels, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [line], False, color, thickness, cv2.LINE_AA)


def _text(image, text, position, color, size=0.52, *, thickness=1):
    cv2.putText(
        image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA
    )