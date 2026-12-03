"""走行マップ（マッピング・キューブ運搬・自律探索フェロモン統合）をOpenCVウィンドウに描画する。"""

from contextlib import ExitStack
from math import cos, dist, radians, sin
from time import monotonic

import cv2
import numpy as np

from algorithm.mapping.drive_map import POWER_CUBE_SIDE_MM


WINDOW_NAME = "Cozmo Map"
WIDTH = 420
HEIGHT = 480
CUBE_HEIGHT = 550
INTEGRATED_HEIGHT = 570
PLOT_TOP, PLOT_BOTTOM = 42, 402
REFRESH_SECONDS = 0.1
RECENT_POINTS = 35

BACKGROUND = (25, 23, 18)
GRID = (47, 42, 33)
TRAIL = (120, 116, 52)
RECENT_TRAIL = (225, 215, 60)
EDGE = (75, 100, 255)
BOUNDARY = (65, 210, 245)
ROBOT = (130, 246, 155)
START_MARKER = (240, 200, 110)
SELECTED_START_MARKER = (60, 225, 255)
START_MARKER_RADIUS = 12
PAWN = (75, 175, 255)
START_COLOR = (90, 235, 120)
GOAL_COLOR = (40, 210, 255)
BEST_PATH_COLOR = (255, 120, 255)
TEXT = (222, 224, 224)

CUBE_BUTTONS = {
    "Start": ((16, 488, 196, 521), (255, 190, 110)),
    "Goal": ((212, 488, 392, 521), (200, 130, 255)),
}
INTEGRATED_CUBE_BUTTONS = {
    "Goal": ((16, 502, 392, 535), (200, 130, 255)),
}
CUBE_COLORS = {
    "Start": (255, 190, 110),
    "Goal": (200, 130, 255),
}


class MapWindow:
    def __init__(
        self,
        map_data,
        camera_window_name=None,
        camera_width=0,
        *,
        pheromone_field=None,
        start_corners=(),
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
        self.start_corners = start_corners
        self.selected_corner = None
        self.start_corner_locked = False

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        if camera_window_name is None:
            cv2.moveWindow(WINDOW_NAME, 24, 60)
        else:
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
                    if self.start_corners and self.selected_corner is None:
                        self.click_error = "Choose a numbered start position first"
                    else:
                        self.click_error = None
                        self.pending_cube = None if self.pending_cube == name else name
                    self.last_refresh = None
                    return

        if self.projection and 0 <= x < WIDTH and PLOT_TOP <= y <= PLOT_BOTTOM:
            origin_x, origin_y, scale = self.projection
            if scale <= 0:
                return
            point = ((x - origin_x) / scale, (origin_y - y) / scale)

            if self.pending_cube:
                self._assign_point(self.pending_cube, point)
                self.pending_cube = None
                self.last_refresh = None
                return

            if self.start_corners and not self.start_corner_locked:
                nearest = min(self.start_corners, key=lambda corner: dist(point, corner.position))
                if dist(point, nearest.position) * scale <= START_MARKER_RADIUS:
                    self.selected_corner = nearest
                    self.click_error = None
                    self.last_refresh = None
                    return
                if self.selected_corner is None:
                    self.click_error = "Choose a numbered start position first"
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

    def refresh(self, *, display_status=None):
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

        start_corners = self.start_corners
        if self.start_corner_locked:
            start_corners = (self.selected_corner,)
        elif start_corners:
            status = (
                "Click a numbered start position"
                if self.selected_corner is None
                else f"Start {self.selected_corner.number}: align Cozmo, then set Goal"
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
            status=self.click_error or display_status or status,
            buttons=self._active_buttons(),
            start_corners=start_corners,
            selected_corner=self.selected_corner,
        )
        cv2.imshow(WINDOW_NAME, image)
        self.last_refresh = now


def show_measurement_map(map_data, start_measurement):
    """計測ワーカーを動かし、失敗時はマップ画面から再試行できるようにする。"""
    try:
        map_window = MapWindow(map_data)
        print("マップ画面でQ・Esc・閉じるボタンを押すと終了します。")
        with ExitStack() as attempt:
            attempt.enter_context(start_measurement())
            while True:
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or not map_window.is_open():
                    break
                if key in (10, 13) and map_data.retry_pending():
                    attempt.close()
                    map_data.reset()
                    attempt.enter_context(start_measurement())
                status = (
                    "Reposition Cozmo and press Enter to retry"
                    if map_data.retry_pending()
                    else None
                )
                map_window.refresh(display_status=status)
    finally:
        cv2.destroyAllWindows()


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


def _compute_projection(points):
    if not points:
        points = [(0.0, 0.0)]
    xs, ys = zip(*points)
    center_x = (min(xs) + max(xs)) / 2
    center_y = (min(ys) + max(ys)) / 2
    span_x = max(300.0, max(xs) - min(xs) + 80.0)
    span_y = max(300.0, max(ys) - min(ys) + 80.0)
    scale = min((WIDTH - 36) / span_x, (PLOT_BOTTOM - PLOT_TOP - 24) / span_y)
    origin_x = WIDTH / 2 - center_x * scale
    origin_y = (PLOT_TOP + PLOT_BOTTOM) / 2 + center_y * scale
    return origin_x, origin_y, scale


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
    start_corners=(),
    selected_corner=None,
):
    has_pheromone = pheromone_snap is not None
    has_cubes = cube_points is not None
    if has_pheromone and has_cubes:
        canvas_height = INTEGRATED_HEIGHT
    elif has_cubes:
        canvas_height = CUBE_HEIGHT
    elif has_pheromone:
        canvas_height = 505
    else:
        canvas_height = HEIGHT

    image = np.full((canvas_height, WIDTH, 3), BACKGROUND, dtype=np.uint8)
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

    origin_x, origin_y, scale = _compute_projection(points)

    def to_pixel(point):
        x, y = point
        return round(origin_x + x * scale), round(origin_y - y * scale)

    _draw_grid(image, to_pixel((0.0, 0.0)), round(100 * scale))

    # フェロモンヒートマップと最短経路ライン
    if has_pheromone:
        cell_mm = pheromone_snap["cell_size_mm"]
        half_px = max(3, int(round(cell_mm * scale * 0.46)))
        goal_cells = pheromone_snap["goal_cells"]
        max_val = max(goal_cells.values()) if goal_cells else 1.0
        max_val = max(max_val, 5.0)

        for (gx, gy), val in goal_cells.items():
            cx, cy = to_pixel((gx * cell_mm, gy * cell_mm))
            if not (PLOT_TOP <= cy <= PLOT_BOTTOM):
                continue
            ratio = min(1.0, val / max_val)
            color = (
                int(30 + 30 * ratio),
                int(45 + 165 * ratio),
                int(95 + 160 * ratio),
            )
            cv2.rectangle(
                image,
                (cx - half_px, cy - half_px),
                (cx + half_px, cy + half_px),
                color,
                -1,
            )

        best_cells = pheromone_snap.get("best_path_cells", [])
        if len(best_cells) >= 2:
            best_pixels = [
                to_pixel((gx * cell_mm, gy * cell_mm)) for gx, gy in best_cells
            ]
            _draw_trail(image, best_pixels, BEST_PATH_COLOR, 2)

    pixels = [to_pixel(point) for point in trail]
    _draw_trail(image, pixels, TRAIL, 2)
    _draw_trail(image, pixels[-RECENT_POINTS:], RECENT_TRAIL, 3)
    if pixels:
        cv2.circle(image, pixels[0], 5, TEXT, 1, cv2.LINE_AA)

    for start, end in segments:
        cv2.line(image, to_pixel(start), to_pixel(end), BOUNDARY, 2, cv2.LINE_AA)

    for edge in edges:
        cv2.drawMarker(image, to_pixel(edge), EDGE, cv2.MARKER_TILTED_CROSS, 14, 2)

    for corner in start_corners:
        center_x, center_y = to_pixel(corner.position)
        heading = radians(corner.heading_deg)
        tip = (center_x + round(28 * cos(heading)), center_y - round(28 * sin(heading)))
        color = SELECTED_START_MARKER if corner == selected_corner else START_MARKER
        cv2.arrowedLine(image, (center_x, center_y), tip, color, 2, cv2.LINE_AA)
        cv2.circle(image, (center_x, center_y), START_MARKER_RADIUS, color, cv2.FILLED, cv2.LINE_AA)
        _text(image, str(corner.number), (center_x - 4, center_y + 5), BACKGROUND)

    # 発見キューブ (Start) と運搬先 (Goal) の描画・下部ボタン
    if has_cubes:
        plot = image[PLOT_TOP:PLOT_BOTTOM + 1]
        for name in ("Start", "Goal"):
            if name in cube_points:
                color = CUBE_COLORS[name]
                x, y = cube_points[name]
                half_side = POWER_CUBE_SIDE_MM / 2
                left_px, top_px = to_pixel((x - half_side, y + half_side))
                right_px, bottom_px = to_pixel((x + half_side, y - half_side))
                corner = (left_px, top_px - PLOT_TOP)
                opposite = (right_px, bottom_px - PLOT_TOP)
                cv2.rectangle(plot, corner, opposite, color, cv2.FILLED)
                if right_px - left_px >= 14:
                    cube_cx, cube_cy = to_pixel((x, y))
                    cv2.rectangle(
                        plot,
                        (corner[0] + 2, corner[1] + 2),
                        (opposite[0] - 2, opposite[1] - 2),
                        BACKGROUND,
                        1,
                    )
                    _text(
                        plot,
                        name[0],
                        (cube_cx - 4, cube_cy - PLOT_TOP + 5),
                        BACKGROUND,
                        0.42,
                    )

        for name, ((left, top, right, bottom), color) in buttons.items():
            active = name == pending_cube
            cv2.rectangle(
                image, (left, top), (right, bottom), color, cv2.FILLED if active else 1
            )
            label = f"{name} cube" + ("  [set]" if name in cube_points else "")
            if has_pheromone and name == "Goal":
                label = "Set Goal (or L-Click map)" + (
                    "  [set]" if name in cube_points else ""
                )
            _text(image, label, (left + 10, top + 22), BACKGROUND if active else color)

    if pose is not None:
        x, y, heading = pose
        start_x, start_y = to_pixel((x, y))
        arrow_end = (
            start_x + round(17 * cos(heading)),
            start_y - round(17 * sin(heading)),
        )
        cv2.circle(image, (start_x, start_y), 5, ROBOT, -1, cv2.LINE_AA)
        cv2.arrowedLine(image, (start_x, start_y), arrow_end, ROBOT, 2, cv2.LINE_AA)

    for pawn in pawns or ():
        _draw_pawn(image, to_pixel(pawn), pawn)

    if paused:
        title = "Map paused"
    elif has_pheromone and has_cubes:
        title = "Cozmo Auto-Search + Cube Map"
    elif has_pheromone:
        title = "Cozmo Pheromone Map"
    elif has_cubes:
        title = "Cozmo Cube Delivery Map"
    else:
        title = "Cozmo Map"
    _text(image, title, (16, 28), TEXT, 0.60)
    if pose is None and not start_corners:
        message = status or "Waiting for robot position..."
        _text(image, message, (35, 234), TEXT)

    if has_pheromone:
        best_len = pheromone_snap.get("best_length_mm")
        status_text = (
            f"Shortest path: {best_len / 10:.1f} cm  |  {_size_label(bounds)}"
            if best_len is not None
            else _size_label(bounds)
        )
        _text(image, status_text, (16, 425), TEXT, 0.46)
        _text(image, "Pheromone", (16, 449), (60, 180, 255))
        _text(image, "Best", (108, 449), BEST_PATH_COLOR)
        _text(image, "S:Found", (160, 449), CUBE_COLORS["Start"])
        _text(image, "G:Goal", (232, 449), CUBE_COLORS["Goal"])
        _text(image, "Pawn", (302, 449), PAWN)
        _text(
            image,
            "L-Click: Goal  |  H: Home  |  X: Clear",
            (16, 474),
            TEXT,
            0.41,
        )
        if has_cubes:
            hint = (
                "Click the map to place Goal"
                if pending_cube
                else (status or "Roaming: auto-finds cubes and delivers to Goal")
            )
            _text(image, hint, (16, 558), TEXT, 0.43)
    else:
        _text(image, _size_label(bounds), (16, 425), TEXT, 0.52)
        _text(image, "Trail", (16, 449), RECENT_TRAIL)
        _text(image, "X  Edge hit", (80, 449), EDGE)
        _text(image, "Fitted edge", (181, 449), BOUNDARY)
        _text(image, "Cozmo", (303, 449), ROBOT)
        _text(image, "Circle: start of trail", (16, 469), TEXT)
        if has_cubes:
            hint = (
                f"Click the map to place the {pending_cube.lower()} marker"
                if pending_cube
                else (status or "Select a cube, then click the map")
            )
            _text(image, hint, (16, 541), TEXT, 0.44)

    return image, (origin_x, origin_y, scale)


def _draw_pawn(image, pixel, position):
    x, y = pixel
    body = np.array(
        [
            (x - 8, y - 5),
            (x - 8, y - 9),
            (x - 4, y - 10),
            (x - 2, y - 16),
            (x + 2, y - 16),
            (x + 4, y - 10),
            (x + 8, y - 9),
            (x + 8, y - 5),
        ],
        dtype=np.int32,
    )
    cv2.polylines(image, [body], True, BACKGROUND, 3, cv2.LINE_AA)
    cv2.fillPoly(image, [body], PAWN, cv2.LINE_AA)
    cv2.circle(image, (x, y - 19), 6, BACKGROUND, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y - 19), 4, PAWN, -1, cv2.LINE_AA)
    cv2.circle(image, pixel, 4, BACKGROUND, -1, cv2.LINE_AA)
    cv2.circle(image, pixel, 2, PAWN, -1, cv2.LINE_AA)
    label = f"({position[0] / 10:.1f}, {position[1] / 10:.1f})"
    (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    label_x = x + 11 if x + 11 + label_width < WIDTH - 5 else x - 11 - label_width
    cv2.putText(
        image,
        label,
        (label_x, y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        BACKGROUND,
        3,
        cv2.LINE_AA,
    )
    _text(image, label, (label_x, y - 6), PAWN, 0.38)


def _size_label(bounds):
    if bounds is None:
        return "Fitted edges: 0/4"
    sizes = [size for size in (bounds.axis_u_mm, bounds.axis_v_mm) if size is not None]
    if len(sizes) == 2:
        long_side, short_side = sorted(sizes, reverse=True)
        return f"Table estimate: {long_side / 10:.1f} x {short_side / 10:.1f} cm"
    count = len(bounds.segments_mm)
    if sizes:
        return f"Span estimate: {sizes[0] / 10:.1f} cm  ({count}/4 edges)"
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


def _text(image, text, position, color, size=0.47):
    cv2.putText(
        image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA
    )
