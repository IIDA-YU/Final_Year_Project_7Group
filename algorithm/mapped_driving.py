"""学習マップを使ってStartキューブに接近し、マーカーの正面に移動する。"""

from dataclasses import dataclass, replace
from math import atan2, cos, degrees, dist, radians, sin
from time import monotonic

from algorithm.mapping.drive_limits import heading_vector, rotate_point
from algorithm.table_roaming import (
    angle_difference,
    drive_in_background,
    turn_in_place,
    wait_for_braking,
)


FORWARD_SPEED_MMPS = 20.0
MIN_SENSOR_CLEARANCE_MM = 30.0
STOP_MARGIN_MM = 10.0
TURN_MARGIN_MM = 15.0
FORWARD_LOOKAHEAD_MM = FORWARD_SPEED_MMPS * 1.0
START_SEARCH_RADIUS_MM = 130.0
START_STANDOFF_MM = 75.0
CUBE_STANDOFF_MM = 95.0
MAX_STEP_MM = 25.0
MIN_STEP_MM = 5.0
OBSERVATION_TIMEOUT_SECONDS = 5.0
RUN_TIMEOUT_SECONDS = 180.0
MARKER_TIMEOUT_SECONDS = 5.0
MARKER_CUBE_MATCH_MM = 50.0
MARKER_POSITION_TOLERANCE_MM = 12.0
MARKER_HEADING_TOLERANCE_DEG = 12.0
CUBE_KEEP_OUT_MM = 75.0
FRONT_DETOUR_MM = 120.0

# 焦点距離は320×240画像を基準とする。取付位置は暫定値。
# 最低角度の-25°から持ち上げ、接近したキューブの下端も画面内に収める。
CUBE_CAMERA_PITCH_RAD = radians(-10.0)
FOCAL_LENGTH_PX = 235.0
CUBE_HEIGHT_MM = 44.0
CAMERA_FORWARD_MM = 20.0


@dataclass(frozen=True)
class CubeFace:
    cube_type: object
    center: tuple[float, float]
    outward_heading: float


def drive_on_map(robot, drive_map):
    def drive(robot, read):
        try:
            _navigate(robot, read, drive_map)
        except RuntimeError:
            drive_map.set_status("Stopped. See terminal for details")
            raise
        finally:
            drive_map.pause()

    return drive_in_background(robot, drive)


def _navigate(robot, read, drive_map):
    table = drive_map.table
    start_x, start_y = drive_map.start_position
    origin = None
    rotation = 0.0
    deadline = None
    # 旋回中のセンサー軌道全体が内側に収まるよう、機体原点の制限を決める。
    inset = MIN_SENSOR_CLEARANCE_MM + drive_map.sensor_forward_mm + TURN_MARGIN_MM

    def read_aligned():
        nonlocal origin, rotation
        state = read()
        if origin is None:
            origin = state.position
            rotation = drive_map.start_heading - state.heading_deg

        x, y = state.position
        dx, dy = rotate_point((x - origin[0], y - origin[1]), rotation)
        position = (start_x + dx, start_y + dy)
        heading = state.heading_deg + rotation
        drive_map.record_pose(position, heading)

        if state.cliff_detected:
            drive_map.record_cliff(position, heading)
            raise RuntimeError("走行中に段差を検知しました。マップとCozmoの位置を確認してください。")

        if deadline is None:
            return replace(state, position=position, heading_deg=heading)
        if monotonic() >= deadline:
            raise RuntimeError("キューブへの接近・正面移動が時間内に完了しませんでした。")
        if not drive_map.cube_frame()[0]:
            raise RuntimeError("走行中にカメラがOFFになりました。")
        sensor = drive_map.sensor_position(position, heading)
        if min(table.clearances(sensor)) <= MIN_SENSOR_CLEARANCE_MM + STOP_MARGIN_MM:
            raise RuntimeError("センサーが机の端に近づきすぎました。マップとCozmoの位置を確認してください。")
        return replace(state, position=position, heading_deg=heading)

    state = read_aligned()
    while (target := drive_map.claim_start()) is None:
        state = read_aligned()

    deadline = monotonic() + RUN_TIMEOUT_SECONDS
    if min(table.clearances(target)) <= inset + FORWARD_LOOKAHEAD_MM:
        print("Startは机の縁に近いため、内側の走行可能な範囲から探します。")

    drive_map.set_status("Heading toward Start")
    state = _turn_toward(robot, read_aligned, state, table, inset, _bearing(state.position, target))
    scan_heading = state.heading_deg
    scan_step = 0
    previous_cube = None
    while True:
        state, cube = _observe_cube(read_aligned, drive_map, target, previous_cube)
        if cube is not None:
            if previous_cube is None:
                drive_map.set_status("Approaching Start cube")
            previous_cube = cube
            gap = dist(state.position, cube) - CUBE_STANDOFF_MM
            if gap <= MIN_STEP_MM:
                drive_map.correct_start(cube)
                print(f"Startキューブの位置を更新しました。X={cube[0]:.1f} mm, Y={cube[1]:.1f} mm")
                _align_to_marker(robot, read_aligned, drive_map, inset, cube)
                return
            heading = _bearing(state.position, cube)
            if abs(angle_difference(heading, state.heading_deg)) > 7.0:
                state = _turn_toward(robot, read_aligned, state, table, inset, heading)
                continue
        elif previous_cube is not None:
            raise RuntimeError("接近中にStartキューブを見失いました。")
        else:
            gap = dist(state.position, target) - START_STANDOFF_MM if not scan_step else 0.0

        clearance = table.approaching_edge(state.position, state.heading_deg, inset_mm=inset)
        distance = min(gap, MAX_STEP_MM, clearance.travel_mm - FORWARD_LOOKAHEAD_MM)
        if distance >= MIN_STEP_MM:
            state = _advance_step(robot, read_aligned, state, distance)
        elif cube is not None:
            drive_map.correct_start(cube)
            print("机の縁の手前で停止し、Startキューブの位置を更新しました。")
            return
        elif scan_step < 7:
            drive_map.set_status("Searching near Start")
            scan_step += 1
            state = _turn_toward(
                robot, read_aligned, state, table, inset, scan_heading + 45.0 * scan_step,
            )
        else:
            raise RuntimeError("Start付近にキューブを検知できませんでした。")


def _require_turn_room(table, state, inset):
    if min(table.clearances(state.position)) <= inset:
        raise RuntimeError("机の端から十分に離れて旋回できません。Cozmoの位置を確認してください。")


def _bearing(position, target):
    return degrees(atan2(target[1] - position[1], target[0] - position[0]))


def _turn_toward(robot, read, state, table, inset, heading):
    change = angle_difference(heading, state.heading_deg)
    if abs(change) <= 3.0:
        return state
    _require_turn_room(table, state, inset)
    return turn_in_place(robot, read, state, 1 if change > 0 else -1, abs(change))


def _advance_step(robot, read, state, distance):
    start = state.position
    deadline = monotonic() + distance / FORWARD_SPEED_MMPS + 1.0
    robot.drive_wheels(FORWARD_SPEED_MMPS, FORWARD_SPEED_MMPS)
    try:
        while dist(state.position, start) < distance:
            state = read()
            if monotonic() >= deadline:
                raise RuntimeError("予定した距離まで前進できませんでした。")
    finally:
        robot.stop_all_motors()
    return wait_for_braking(read)


def _observe_cube(read, drive_map, target, previous_cube):
    # 制動後の映像だけ使い、移動中の古い検知枠を現在位置と組み合わせない。
    stopped_at = monotonic()
    while True:
        state = read()
        _, frame = drive_map.cube_frame()
        now = monotonic()
        if frame is not None and frame.received_at >= max(stopped_at, now - 2.0):
            candidates = (
                point for point in _cube_positions(state, *frame.size, frame.boxes, frame.pitch_rad)
                if dist(point, target) <= START_SEARCH_RADIUS_MM
                and min(drive_map.table.clearances(point)) > 0
                and (previous_cube is None or dist(point, previous_cube) <= 50.0)
            )
            reference = previous_cube if previous_cube is not None else target
            return state, min(candidates, key=lambda point: dist(point, reference), default=None)
        if now - stopped_at >= OBSERVATION_TIMEOUT_SECONDS:
            raise RuntimeError("キューブ検知用の新しい映像を受信できません。")


def _align_to_marker(robot, read, drive_map, inset, cube):
    try:
        from pycozmo.marker_detection import observe_markers
    except ModuleNotFoundError as error:
        if error.name != "pycozmo.marker_detection":
            raise
        drive_map.set_status("Cube reached. Marker module unavailable")
        print("正面移動には純正マーカー検出対応のPyCozmoが必要です。READMEを確認してください。")
        return

    table = drive_map.table
    drive_map.set_status("Reading cube marker")
    marker_calibration = getattr(robot, "camera_calibration", None)
    state, face = _observe_marker(read, drive_map, observe_markers, marker_calibration, cube)
    for attempt in range(3):
        if face is None:
            drive_map.set_status("Stopped. Cube marker not confirmed")
            print("キューブ側面のマーカーを確認できなかったため停止しました。")
            return

        drive_map.correct_start(face.center)
        nx, ny = heading_vector(face.outward_heading)
        front = (face.center[0] + nx * CUBE_STANDOFF_MM, face.center[1] + ny * CUBE_STANDOFF_MM)
        heading = face.outward_heading + 180.0
        if (dist(state.position, front) <= MARKER_POSITION_TOLERANCE_MM
                and abs(angle_difference(heading, state.heading_deg)) <= MARKER_HEADING_TOLERANCE_DEG):
            drive_map.set_status("Aligned with cube marker")
            print("Startキューブのマーカー正面に停止しました。")
            return
        if attempt == 2:
            break

        route = _front_route(table, inset, state.position, front, face.center)
        if route is None:
            drive_map.set_status("Stopped. No safe route to cube front")
            print("キューブと机の縁から距離を取れる経路が見つからないため停止しました。")
            return

        drive_map.set_status("Moving to cube marker front")
        for waypoint in route:
            state = _move_to_front_waypoint(robot, read, state, table, inset, waypoint, face.center)
        _turn_toward(robot, read, state, table, inset, heading)
        state, face = _observe_marker(read, drive_map, observe_markers, marker_calibration, face.center, face)

    drive_map.set_status("Stopped. Cube alignment incomplete")
    print("キューブの正面位置を確認できる範囲まで補正できなかったため停止しました。")


def _observe_marker(read, drive_map, observe_markers, calibration, cube, expected_face=None):
    started_at = last_frame_at = monotonic()
    previous_face = None
    while True:
        state = read()
        if monotonic() - started_at >= MARKER_TIMEOUT_SECONDS:
            return state, None
        _, frame = drive_map.cube_frame()
        if frame is None or frame.received_at <= last_frame_at:
            continue
        last_frame_at = frame.received_at
        markers = observe_markers(frame.image, calibration, frame.pitch_rad, frame.body_pitch_rad)
        candidates = []
        for marker in markers:
            x, y, z = marker.position
            if marker.cube is None or abs(marker.normal[2]) > 0.25 or not 10.0 < z < 37.0:
                continue
            # 側面中央から法線と逆向きに半辺長を足すとキューブ中心になる。
            dx, dy = rotate_point((x, y), state.heading_deg)
            heading = state.heading_deg + degrees(marker.facing)
            nx, ny = heading_vector(heading)
            if -(dx * nx + dy * ny) < 0.3 * dist((0.0, 0.0), (dx, dy)):
                continue
            center = (state.position[0] + dx - nx * CUBE_HEIGHT_MM / 2,
                      state.position[1] + dy - ny * CUBE_HEIGHT_MM / 2)
            if dist(center, cube) > MARKER_CUBE_MATCH_MM or min(drive_map.table.clearances(center)) <= 0:
                continue
            face = CubeFace(marker.cube, center, heading)
            if expected_face is None or _same_cube_face(face, expected_face):
                candidates.append(face)

        # 2枚の新しい画像で同じ側面が確認できてから走行に使う。
        if previous_face is not None:
            for face in candidates:
                if _same_cube_face(face, previous_face):
                    return state, face
        previous_face = min(candidates, key=lambda face: dist(face.center, cube), default=None)


def _same_cube_face(face, other):
    return (face.cube_type == other.cube_type
            and dist(face.center, other.center) <= 20.0
            and abs(angle_difference(face.outward_heading, other.outward_heading)) <= 20.0)


def _front_route(table, inset, start, front, cube):
    if dist(start, front) <= MARKER_POSITION_TOLERANCE_MM:
        return ()
    if min(table.clearances(start)) <= inset or dist(start, cube) <= CUBE_KEEP_OUT_MM:
        return None

    # 直線がキューブに近すぎるときは、キューブから離れた中間点を通る。
    start_angle = _bearing(cube, start)
    half_turn = angle_difference(_bearing(cube, front), start_angle) / 2
    dx, dy = heading_vector(start_angle + half_turn)
    detour = (cube[0] + FRONT_DETOUR_MM * dx, cube[1] + FRONT_DETOUR_MM * dy)
    for route in ((front,), (detour, front)):
        inside_table = all(min(table.clearances(point)) > inset + FORWARD_LOOKAHEAD_MM for point in route)
        if inside_table and all(
            _segment_clearance(a, b, cube) > CUBE_KEEP_OUT_MM + 5.0
            for a, b in zip((start, *route), route)
        ):
            return route
    return None


def _segment_clearance(start, end, cube):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dy * dy
    if length2 == 0:
        return dist(start, cube)
    fraction = ((cube[0] - start[0]) * dx + (cube[1] - start[1]) * dy) / length2
    fraction = max(0.0, min(1.0, fraction))
    return dist(cube, (start[0] + dx * fraction, start[1] + dy * fraction))


def _move_to_front_waypoint(robot, read, state, table, inset, waypoint, cube):
    def read_clear_of_cube():
        current = read()
        if dist(current.position, cube) <= CUBE_KEEP_OUT_MM:
            raise RuntimeError("機体がキューブに近づきすぎたため停止しました。")
        return current

    while dist(state.position, waypoint) > MIN_STEP_MM:
        state = _turn_toward(robot, read_clear_of_cube, state, table, inset, _bearing(state.position, waypoint))
        clearance = table.approaching_edge(state.position, state.heading_deg, inset_mm=inset)
        step = min(MAX_STEP_MM, dist(state.position, waypoint), clearance.travel_mm - FORWARD_LOOKAHEAD_MM)
        ux, uy = heading_vector(state.heading_deg)
        end = (state.position[0] + ux * (step + 5.0), state.position[1] + uy * (step + 5.0))
        if step < MIN_STEP_MM or _segment_clearance(state.position, end, cube) <= CUBE_KEEP_OUT_MM:
            raise RuntimeError("正面へ移動するための前方の余裕が不足しています。")
        state = _advance_step(robot, read_clear_of_cube, state, step)
    return state


def _cube_positions(state, width, height, boxes, pitch_rad):
    focal_x = FOCAL_LENGTH_PX * width / 320.0
    focal_y = FOCAL_LENGTH_PX * height / 240.0
    cos_pitch = cos(pitch_rad)
    sin_pitch = sin(pitch_rad)
    for x1, y1, x2, y2 in boxes:
        if not (1 < x1 < x2 < width - 1 and 1 < y1 < y2 < height - 1 and y2 - y1 >= height / 60):
            continue
        # 枠の上下を機体座標へ戻し、同じ前方距離にある縦辺として距離を推定する。
        top_forward = cos_pitch - sin_pitch * (height / 2 - y1) / focal_y
        bottom_forward = cos_pitch - sin_pitch * (height / 2 - y2) / focal_y
        depth = CUBE_HEIGHT_MM * focal_y * top_forward * bottom_forward / (y2 - y1)
        center_forward = (top_forward + bottom_forward) / 2
        lateral = (width / 2 - (x1 + x2) / 2) * depth / (focal_x * center_forward)
        dx, dy = rotate_point((CAMERA_FORWARD_MM + depth + CUBE_HEIGHT_MM / 2, lateral), state.heading_deg)
        yield state.position[0] + dx, state.position[1] + dy
