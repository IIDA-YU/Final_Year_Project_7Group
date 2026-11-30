"""走行マップ（および仮想フェロモン）をOpenCVのウィンドウに描画する。"""

from math import cos, sin
from time import monotonic

import cv2
import numpy as np


WINDOW_NAME = "Cozmo Map"
WIDTH, HEIGHT = 420, 480
PHEROMONE_HEIGHT = 505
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
PAWN = (75, 175, 255)
START_COLOR = (90, 235, 120)
GOAL_COLOR = (40, 210, 255)
BEST_PATH_COLOR = (255, 120, 255)
TEXT = (222, 224, 224)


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
        self.pawn_positions = getattr(map_data, "pawn_positions", None)
        self.pheromone_field = pheromone_field
        self.last_refresh = None
        self._view_transform = (0.0, 0.0, 0.5)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(camera_window_name, 24, 60)
        cv2.moveWindow(WINDOW_NAME, 24 + camera_width + 28, 60)
        if self.pheromone_field is not None:
            cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
        self.refresh()

    def _on_mouse(self, event, px, py, flags, param):
        if self.pheromone_field is None:
            return
        if not (PLOT_TOP <= py <= PLOT_BOTTOM):
            return
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return

        center_x, center_y, scale = self._view_transform
        if scale <= 0:
            return
        world_x = center_x + (px - WIDTH / 2.0) / scale
        world_y = center_y - (py - (PLOT_TOP + PLOT_BOTTOM) / 2.0) / scale

        if event == cv2.EVENT_LBUTTONDOWN:
            self.pheromone_field.set_goal(world_x, world_y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.pheromone_field.set_start(world_x, world_y)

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
        image, self._view_transform = _draw_map_with_transform(
            trail,
            edges,
            pose,
            paused,
            bounds,
            pawns=pawns,
            pheromone_snap=pheromone_snap,
        )
        cv2.imshow(WINDOW_NAME, image)
        self.last_refresh = now


def draw_map(trail, edges, pose, paused, bounds=None, *, pawns=None, pheromone_snap=None):
    image, _ = _draw_map_with_transform(
        trail, edges, pose, paused, bounds, pawns=pawns, pheromone_snap=pheromone_snap
    )
    return image


def _draw_map_with_transform(
    trail, edges, pose, paused, bounds=None, *, pawns=None, pheromone_snap=None
):
    canvas_height = PHEROMONE_HEIGHT if pheromone_snap is not None else HEIGHT
    image = np.full((canvas_height, WIDTH, 3), BACKGROUND, dtype=np.uint8)
    segments = () if bounds is None else bounds.segments_mm
    endpoints = [point for segment in segments for point in segment]
    points = list(trail) + list(edges) + endpoints
    if pheromone_snap is not None:
        if pheromone_snap["start_mm"] is not None:
            points.append(pheromone_snap["start_mm"])
        if pheromone_snap["goal_mm"] is not None:
            points.append(pheromone_snap["goal_mm"])
    if not points:
        points = [(0.0, 0.0)]

    xs, ys = zip(*points)
    center_x = (min(xs) + max(xs)) / 2
    center_y = (min(ys) + max(ys)) / 2
    span_x = max(300.0, max(xs) - min(xs) + 80.0)
    span_y = max(300.0, max(ys) - min(ys) + 80.0)
    scale = min((WIDTH - 36) / span_x, (PLOT_BOTTOM - PLOT_TOP - 24) / span_y)

    def to_pixel(point):
        x, y = point
        return (
            round(WIDTH / 2 + (x - center_x) * scale),
            round((PLOT_TOP + PLOT_BOTTOM) / 2 - (y - center_y) * scale),
        )

    _draw_grid(image, to_pixel((0.0, 0.0)), round(100 * scale))

    # フェロモンヒートマップと最短経路ライン
    if pheromone_snap is not None:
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

    if pheromone_snap is not None:
        if pheromone_snap["start_mm"] is not None:
            sx, sy = to_pixel(pheromone_snap["start_mm"])
            cv2.circle(image, (sx, sy), 9, START_COLOR, 2, cv2.LINE_AA)
            _text(image, "S", (sx - 5, sy + 5), START_COLOR, 0.45)
        if pheromone_snap["goal_mm"] is not None:
            gx, gy = to_pixel(pheromone_snap["goal_mm"])
            cv2.circle(image, (gx, gy), 10, GOAL_COLOR, 2, cv2.LINE_AA)
            cv2.circle(image, (gx, gy), 4, GOAL_COLOR, -1, cv2.LINE_AA)
            _text(image, "G", (gx + 11, gy + 5), GOAL_COLOR, 0.5)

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

    title = "Map paused" if paused else (
        "Cozmo Pheromone Map" if pheromone_snap is not None else "Cozmo Map"
    )
    _text(image, title, (16, 28), TEXT, 0.62)
    if pose is None:
        _text(image, "Waiting for robot position...", (80, 234), TEXT)

    if pheromone_snap is not None:
        best_len = pheromone_snap.get("best_length_mm")
        status_text = (
            f"Shortest path: {best_len / 10:.1f} cm  |  {_size_label(bounds)}"
            if best_len is not None
            else _size_label(bounds)
        )
        _text(image, status_text, (16, 425), TEXT, 0.46)
        _text(image, "Pheromone", (16, 449), (60, 180, 255))
        _text(image, "Best", (108, 449), BEST_PATH_COLOR)
        _text(image, "S:Start", (160, 449), START_COLOR)
        _text(image, "G:Goal", (228, 449), GOAL_COLOR)
        _text(image, "Pawn", (302, 449), PAWN)
        _text(
            image,
            "L-Click: Goal  |  R-Click: Start  |  X: Clear",
            (16, 474),
            TEXT,
            0.44,
        )
        _text(image, "Circle: start point   C: Toggle camera", (16, 494), TEXT, 0.42)
    else:
        _text(image, _size_label(bounds), (16, 425), TEXT, 0.52)
        _text(image, "Trail", (16, 449), RECENT_TRAIL)
        _text(image, "X  Edge hit", (80, 449), EDGE)
        _text(image, "Fitted edge", (181, 449), BOUNDARY)
        _text(image, "Cozmo", (303, 449), ROBOT)
        _text(image, "Circle: start point", (16, 469), TEXT)
        if pawns is not None:
            _text(image, "Pawn (x, y) cm", (181, 469), PAWN)

    return image, (center_x, center_y, scale)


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