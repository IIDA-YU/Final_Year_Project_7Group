"""学習マップを使ってStartキューブを拾い、Goalまで運ぶ。"""

from dataclasses import dataclass, replace
from math import atan2, ceil, cos, degrees, dist, radians, sin, sqrt
from time import monotonic

from pycozmo.robot import MAX_LIFT_HEIGHT, MIN_LIFT_HEIGHT

from algorithm.mapping.drive_limits import heading_vector, rotate_point
from algorithm.mapping.drive_map import POWER_CUBE_SIDE_MM
from algorithm.table_roaming import (
    TURN_SPEED,
    TURN_TOLERANCE_DEG,
    angle_difference,
    drive_in_background,
    turn_in_place,
    wait_for_braking,
)


FORWARD_SPEED_MMPS = 20.0
PROGRESS_CHECK_SECONDS = 1.0
MIN_PROGRESS_MM = 3.0
MIN_SENSOR_CLEARANCE_MM = 30.0
STOP_MARGIN_MM = 10.0
TURN_MARGIN_MM = 15.0
FORWARD_LOOKAHEAD_MM = FORWARD_SPEED_MMPS * 1.0
START_SEARCH_RADIUS_MM = 150.0
START_STANDOFF_MM = 75.0
CUBE_STANDOFF_MM = 95.0
MAX_STEP_MM = 25.0
MIN_STEP_MM = 5.0
OBSERVATION_TIMEOUT_SECONDS = 5.0
RUN_TIMEOUT_SECONDS = 180.0
MARKER_TIMEOUT_SECONDS = 5.0
MARKER_CUBE_MATCH_MM = 50.0
FRONT_WAYPOINT_TOLERANCE_MM = 8.0
FRONT_HANDOFF_LATERAL_MM = 20.0
FRONT_HANDOFF_HEADING_DEG = 22.0
CUBE_KEEP_OUT_MM = 75.0
FRONT_DETOUR_MM = 120.0

# 焦点距離は320×240画像を基準とする。取付位置は暫定値。
# 最低角度の-25°から持ち上げ、接近したキューブの下端も画面内に収める。
CUBE_CAMERA_PITCH_RAD = radians(-10.0)
FOCAL_LENGTH_PX = 235.0
CAMERA_FORWARD_MM = 20.0

# 画面上でキューブが近すぎる・見切れている判定の基準
CLOSE_CUBE_HEIGHT_RATIO = 0.28
CLOSE_CUBE_EDGE_MARGIN_PX = 8

# 距離は機体原点からキューブ中心まで。近すぎてマーカーが隠れる前に再確認する。
PICKUP_RECHECK_MM = 68.0
PICKUP_CONTACT_MM = 47.0
PICKUP_CREEP_MM = 8.0
PICKUP_SPEED_MMPS = 30.0
PICKUP_HEADING_TOLERANCE_DEG = 6.0
PICKUP_AIM_TOLERANCE_DEG = 3.5
PRECISE_TURN_TOLERANCE_DEG = 1.5
PICKUP_HEAD_ANGLE_RAD = radians(-17.0)
PICKUP_RETRY_BACKOFF_MM = 55.0
PICKUP_LIFT_SECONDS = 0.75
LIFT_TOLERANCE_MM = 3.0
ACTUATOR_TIMEOUT_SECONDS = 2.0
PICKUP_CHECK_SECONDS = 3.0
PICKUP_CHECK_MIN_PITCH_RAD = radians(15.0)
# 持ち上げたキューブが近すぎて画角からはみ出す場合は、リフトの高さも変えて確認する。
PICKUP_CHECK_HEIGHTS = ((MAX_LIFT_HEIGHT.mm, (43.0, 22.0)), (85.0, (43.0,)), (70.0, (25.0,)))

# 下ろしたキューブの中心までの機体原点からの距離。
CARRY_OFFSET_MM = 52.5
CARRY_EDGE_MARGIN_MM = POWER_CUBE_SIDE_MM / sqrt(2.0) + STOP_MARGIN_MM
CARRY_STEP_MM = 60.0
CARRY_MAX_HEADING_ERROR_DEG = 8.0
CARRY_TURN_ATTEMPTS = 3
CARRY_CORRECTION_TURN_SPEED_MMPS = 22.0
GOAL_TOLERANCE_MM = 12.0
GOAL_ADJUSTMENT_MM = 8.0
PUT_DOWN_BACKOFF_MM = 30.0


class _VisionPause(Exception):
    """フェロモン走行（モード3）でポーン確認のため一時停止する例外。"""

    def __init__(self, state):
        self.state = state


class DeliveryPathBlocked(RuntimeError):
    """キューブを保持したまま、設置経路を組み直す必要がある。"""


def _wait_for_vision(
    robot,
    read,
    state,
    vision_ready,
    on_vision_stop=None,
    *,
    keep_lift=False,
):
    """視覚フレームの到着・ポーン確認完了まで車輪を止めて待つ。"""
    if not vision_ready():
        if keep_lift:
            robot.drive_wheels(0.0, 0.0)
        else:
            robot.stop_all_motors()
        if on_vision_stop is not None:
            on_vision_stop()
        while not vision_ready():
            state = read()
            if on_vision_stop is not None:
                on_vision_stop()
    return state


def cube_box_proximity(frame):
    """
    最新フレームに正面の近接・見切れキューブが映っているかを返す。
    戻り値: (close_ahead: bool, clipped_bottom: bool)
    """
    if frame is None or not frame.boxes:
        return False, False
    width, height = frame.size
    close_ahead = False
    clipped_bottom = False
    for x1, y1, x2, y2 in frame.boxes:
        box_h = y2 - y1
        if box_h < height / 20.0:
            continue
        cx = (x1 + x2) / 2.0
        in_front_band = 0.15 * width <= cx <= 0.85 * width
        if not in_front_band:
            continue
        if y2 >= height - CLOSE_CUBE_EDGE_MARGIN_PX:
            clipped_bottom = True
            close_ahead = True
        elif box_h >= height * CLOSE_CUBE_HEIGHT_RATIO:
            close_ahead = True
    return close_ahead, clipped_bottom


@dataclass(frozen=True)
class CubeFace:
    cube_type: object
    center: tuple[float, float]
    outward_heading: float


@dataclass(frozen=True)
class DeliveryRoute:
    placement: tuple[float, float]
    waypoints: tuple[tuple[float, float], ...] = ()
    backoff_mm: float = 0.0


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


def acquire_and_pickup_cube(
    robot,
    read_aligned,
    drive_map,
    inset,
    target,
    *,
    raise_on_not_found=False,
):
    """
    Start付近でPower Cubeを探索・接近し、側面マーカーで正面合わせをして持ち上げる。
    戻り値: (最新state, 持ち上げ高さmm または None, 実測キューブ座標 または None)
    """
    table = drive_map.table
    robot.set_head_angle(CUBE_CAMERA_PITCH_RAD)
    head_deadline = monotonic() + 1.2
    state = read_aligned()
    while monotonic() < head_deadline:
        state = read_aligned()
        if abs(robot.head_angle.radians - CUBE_CAMERA_PITCH_RAD) <= radians(2.0):
            break

    if min(table.clearances(target)) <= inset + FORWARD_LOOKAHEAD_MM:
        print("Startは机の縁に近いため、内側の走行可能な範囲から探します。")

    drive_map.set_status("Heading toward Start")
    state = _turn_toward(
        robot, read_aligned, state, table, inset, _bearing(state.position, target)
    )
    scan_heading = state.heading_deg
    scan_step = 0
    previous_cube = None
    clipped_backoffs = 0

    while True:
        state, cube, latest_frame = _observe_cube(
            read_aligned, drive_map, target, previous_cube
        )
        if cube is not None:
            if previous_cube is None:
                drive_map.set_status("Approaching Start cube")
            previous_cube = cube
            gap = dist(state.position, cube) - CUBE_STANDOFF_MM
            if gap <= MIN_STEP_MM:
                drive_map.correct_start(cube)
                print(
                    f"Startキューブの位置を更新しました。X={cube[0]:.1f} mm, Y={cube[1]:.1f} mm"
                )
                carry_height = _pick_up_cube(
                    robot, read_aligned, drive_map, inset, cube
                )
                return read_aligned(), carry_height, cube
            heading = _bearing(state.position, cube)
            if abs(angle_difference(heading, state.heading_deg)) > 7.0:
                state = _turn_toward(robot, read_aligned, state, table, inset, heading)
                continue
        else:
            # 近すぎて画面下端に見切れている場合は、突撃せず少し後退して全体を入れる。
            close_ahead, clipped_bottom = cube_box_proximity(latest_frame)
            if (close_ahead or clipped_bottom) and clipped_backoffs < 2:
                back_clear = table.approaching_edge(
                    state.position, state.heading_deg + 180.0, inset_mm=inset
                ).travel_mm
                backoff = min(55.0, max(0.0, back_clear - STOP_MARGIN_MM))
                if backoff >= 15.0:
                    clipped_backoffs += 1
                    drive_map.set_status("Backing up to view cube cleanly")
                    state = _advance_step(
                        robot, read_aligned, state, backoff, speed=-FORWARD_SPEED_MMPS
                    )
                    continue
                if raise_on_not_found:
                    raise RuntimeError("キューブが近すぎて後退できないため停止しました。")
                print("⚠️ キューブが近すぎて後退できないため持ち上げをスキップします。")
                return state, None, None

            if previous_cube is not None:
                if raise_on_not_found:
                    raise RuntimeError("接近中にStartキューブを見失いました。")
                print("⚠️ 接近中にStartキューブを見失いました。")
                return state, None, None
            gap = (
                dist(state.position, target) - START_STANDOFF_MM
                if not scan_step
                else 0.0
            )

        clearance = table.approaching_edge(
            state.position, state.heading_deg, inset_mm=inset
        )
        distance = min(gap, MAX_STEP_MM, clearance.travel_mm - FORWARD_LOOKAHEAD_MM)
        if distance >= MIN_STEP_MM:
            state = _advance_step(robot, read_aligned, state, distance)
        elif cube is not None:
            drive_map.correct_start(cube)
            print("机の縁の手前で停止し、Startキューブの位置を更新しました。")
            return state, None, cube
        elif scan_step < 7:
            drive_map.set_status("Searching near Start")
            scan_step += 1
            state = _turn_toward(
                robot,
                read_aligned,
                state,
                table,
                inset,
                scan_heading + 45.0 * scan_step,
            )
        else:
            if raise_on_not_found:
                raise RuntimeError("Start付近にキューブを検知できませんでした。")
            print("⚠️ Start付近にキューブを検知できませんでした。")
            return state, None, None


def deliver_cube_at_goal(
    robot, read, drive_map, inset, goal, carry_height, *,
    motion_is_clear=None, read_after_drop=None,
):
    """現在地からGoal座標へキューブを精密設置して後退する。"""
    return _deliver_cube(
        robot, read, drive_map, inset, goal, carry_height,
        motion_is_clear=motion_is_clear, read_after_drop=read_after_drop,
    )


def drop_cube_in_place(robot, read, drive_map, inset):
    """運搬を中断する際、その場で安全にキューブを下ろして可能なら後退する。"""
    drive_map.set_status("Setting cube down safely")
    robot.drive_wheels(0.0, 0.0)
    robot.set_lift_height(MIN_LIFT_HEIGHT.mm)
    state = _wait_for_lift(robot, read, MIN_LIFT_HEIGHT.mm)
    if _has_put_down_room(drive_map.table, inset, state.position, state.heading_deg):
        state = _advance_step(
            robot, read, state, PUT_DOWN_BACKOFF_MM, speed=-FORWARD_SPEED_MMPS
        )
    return state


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
            raise RuntimeError("キューブの運搬試験が時間内に完了しませんでした。")
        if not drive_map.cube_frame()[0]:
            raise RuntimeError("走行中にカメラがOFFになりました。")
        sensor = drive_map.sensor_position(position, heading)
        if min(table.clearances(sensor)) <= MIN_SENSOR_CLEARANCE_MM + STOP_MARGIN_MM:
            raise RuntimeError("センサーが机の端に近づきすぎました。マップとCozmoの位置を確認してください。")
        return replace(state, position=position, heading_deg=heading)

    state = read_aligned()
    while (route := drive_map.claim_route()) is None:
        state = read_aligned()

    target, goal = route
    deadline = monotonic() + RUN_TIMEOUT_SECONDS
    _, carry_height, _ = acquire_and_pickup_cube(
        robot, read_aligned, drive_map, inset, target, raise_on_not_found=True
    )
    if carry_height is not None:
        deadline = monotonic() + RUN_TIMEOUT_SECONDS
        _deliver_cube(robot, read_aligned, drive_map, inset, goal, carry_height)


def _require_turn_room(table, state, inset):
    if min(table.clearances(state.position)) <= inset:
        raise RuntimeError("机の端から十分に離れて旋回できません。Cozmoの位置を確認してください。")


def _bearing(position, target):
    return degrees(atan2(target[1] - position[1], target[0] - position[0]))


def _turn_toward(robot, read, state, table, inset, heading, *, tolerance=TURN_TOLERANCE_DEG, speed=TURN_SPEED):
    change = angle_difference(heading, state.heading_deg)
    if abs(change) <= tolerance:
        return state
    _require_turn_room(table, state, inset)
    return turn_in_place(robot, read, state, 1 if change > 0 else -1, abs(change), tolerance=tolerance, speed=speed)


def _advance_step(robot, read, state, distance, *, speed=FORWARD_SPEED_MMPS):
    start = state.position
    deadline = monotonic() + distance / abs(speed) + 1.0
    robot.drive_wheels(speed, speed)
    try:
        while dist(state.position, start) < distance:
            state = read()
            if monotonic() >= deadline:
                raise RuntimeError("予定した距離まで移動できませんでした。")
    finally:
        # 持ち上げ中の短い前進でも、車輪だけ止めてリフトは動かし続ける。
        robot.drive_wheels(0.0, 0.0)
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
                and (previous_cube is None or dist(point, previous_cube) <= 60.0)
            )
            reference = previous_cube if previous_cube is not None else target
            return (
                state,
                min(candidates, key=lambda point: dist(point, reference), default=None),
                frame,
            )
        if now - stopped_at >= OBSERVATION_TIMEOUT_SECONDS:
            raise RuntimeError("キューブ検知用の新しい映像を受信できません。")


def _pick_up_cube(robot, read, drive_map, inset, cube):
    try:
        from pycozmo.marker_detection import observe_markers
    except ModuleNotFoundError as error:
        if error.name != "pycozmo.marker_detection":
            raise
        drive_map.set_status("Cube reached. Marker module unavailable")
        print("正面移動には純正マーカー検出対応のPyCozmoが必要です。READMEを確認してください。")
        return None

    marker_calibration = getattr(robot, "camera_calibration", None)

    def detect(frame):
        return observe_markers(frame.image, marker_calibration, frame.pitch_rad, frame.body_pitch_rad)

    cube_type = None
    for attempt in range(2):
        state, face = _align_to_marker(robot, read, drive_map, inset, cube, detect, cube_type)
        if face is None:
            return None

        carry_height = _raise_lift_at_cube(robot, read, drive_map, inset, state, face, detect)
        robot.set_head_angle(CUBE_CAMERA_PITCH_RAD)
        if carry_height is not None:
            print("学習済みモデルが持ち上げ確認中にPower Cubeを検知しました。")
            return carry_height

        robot.set_lift_height(MIN_LIFT_HEIGHT.mm)
        state = _wait_for_lift(robot, read, MIN_LIFT_HEIGHT.mm)
        if attempt == 1:
            break
        # ズレを補正できる距離まで戻り、同じキューブの側面を見直す。
        backoff = min(PICKUP_RETRY_BACKOFF_MM, max(0.0, CUBE_STANDOFF_MM - dist(state.position, face.center)))
        if backoff >= MIN_STEP_MM:
            clearance = drive_map.table.approaching_edge(state.position, state.heading_deg + 180.0, inset_mm=inset)
            if clearance.travel_mm <= backoff + STOP_MARGIN_MM:
                break
            drive_map.set_status("Backing up to retry pickup")
            _advance_step(robot, read, state, backoff, speed=-FORWARD_SPEED_MMPS)
        cube, cube_type = face.center, face.cube_type

    drive_map.set_status("Stopped. Cube pickup not confirmed")
    print("キューブを持ち上げたことを確認できなかったため、運搬を中止しました。")
    return None


def _align_to_marker(robot, read, drive_map, inset, cube, detect, cube_type):
    table = drive_map.table
    drive_map.set_status("Reading cube marker")
    state, face = _observe_marker(read, drive_map, detect, cube, cube_type=cube_type)
    for attempt in range(3):
        if face is None:
            drive_map.set_status("Stopped. Cube marker not confirmed")
            print("キューブ側面のマーカーを確認できなかったため停止しました。")
            return state, None

        drive_map.correct_start(face.center)
        dx = state.position[0] - face.center[0]
        dy = state.position[1] - face.center[1]
        along, lateral = rotate_point((dx, dy), -face.outward_heading)
        aim_error = abs(angle_difference(_bearing(state.position, face.center), state.heading_deg))
        # わずかな停止位置やマーカー推定のずれは、接触前の再確認位置へ移動して補正する。
        if (CUBE_KEEP_OUT_MM <= along <= CUBE_STANDOFF_MM + MAX_STEP_MM
                and abs(lateral) <= FRONT_HANDOFF_LATERAL_MM
                and aim_error <= FRONT_HANDOFF_HEADING_DEG):
            return state, face
        if attempt == 2:
            break

        front = _ahead(face.center, face.outward_heading, CUBE_STANDOFF_MM)
        route = _front_route(table, inset, state.position, front, face.center)
        if route is None:
            drive_map.set_status("Stopped. No safe route to cube front")
            print("キューブと机の縁から距離を取れる経路が見つからないため停止しました。")
            return state, None

        drive_map.set_status("Moving to cube marker front")
        for waypoint in route:
            state = _move_to_front_waypoint(robot, read, state, table, inset, waypoint, face.center)
        _turn_toward(robot, read, state, table, inset, _bearing(state.position, face.center),
                     tolerance=PRECISE_TURN_TOLERANCE_DEG)
        state, face = _observe_marker(read, drive_map, detect, face.center, expected_face=face)

    drive_map.set_status("Stopped. Cube alignment incomplete")
    print(
        "キューブの正面位置まで補正できませんでした。"
        f"側面から見た前後距離 {along:.0f} mm、横ずれ {abs(lateral):.0f} mm、向きのずれ {aim_error:.0f}°。"
    )
    return state, None


def _raise_lift_at_cube(robot, read, drive_map, inset, state, face, detect):
    table = drive_map.table
    drive_map.set_status("Preparing lift")
    robot.set_lift_height(MIN_LIFT_HEIGHT.mm)
    state = _wait_for_lift(robot, read, MIN_LIFT_HEIGHT.mm)

    drive_map.set_status("Approaching cube with lift lowered")
    robot.set_head_angle(PICKUP_HEAD_ANGLE_RAD)
    for _ in range(2):
        # 近くで読み直したマーカーでずれが分かった場合は、接触せずに位置だけ補正する。
        recheck = _ahead(face.center, face.outward_heading, PICKUP_RECHECK_MM)
        if dist(state.position, recheck) >= MIN_STEP_MM:
            state = _turn_toward(robot, read, state, table, inset, _bearing(state.position, recheck),
                                 tolerance=PRECISE_TURN_TOLERANCE_DEG)
            if abs(angle_difference(_bearing(state.position, recheck), state.heading_deg)) > PICKUP_AIM_TOLERANCE_DEG:
                print("接触前の再確認位置へ向きを合わせられませんでした。")
                return None
            distance = dist(state.position, recheck)
            end = _ahead(state.position, state.heading_deg, distance + MIN_STEP_MM)
            if _segment_clearance(state.position, end, face.center) <= PICKUP_CONTACT_MM + STOP_MARGIN_MM:
                print("キューブに接触せずに再確認位置まで進める余裕が足りません。")
                return None
            _require_pickup_room(table, inset, state, distance)
            state = _advance_step(robot, read, state, distance, speed=PICKUP_SPEED_MMPS)
        _turn_toward(robot, read, state, table, inset, _bearing(state.position, face.center),
                     tolerance=PRECISE_TURN_TOLERANCE_DEG)

        state, face = _observe_marker(read, drive_map, detect, face.center, expected_face=face)
        if face is None:
            print("接触前にキューブの側面を再確認できませんでした。")
            return None

        heading = _bearing(state.position, face.center)
        face_heading = face.outward_heading + 180.0
        if abs(angle_difference(heading, face_heading)) <= PICKUP_HEADING_TOLERANCE_DEG:
            break
    else:
        print("キューブの正面から横にずれています。")
        return None
    state = _turn_toward(robot, read, state, table, inset, heading, tolerance=PRECISE_TURN_TOLERANCE_DEG)
    if (abs(angle_difference(_bearing(state.position, face.center), state.heading_deg)) > PICKUP_AIM_TOLERANCE_DEG
            or abs(angle_difference(face_heading, state.heading_deg)) > PICKUP_HEADING_TOLERANCE_DEG):
        print("リフトをキューブの正面に向けられませんでした。")
        return None
    distance = dist(state.position, face.center) - PICKUP_CONTACT_MM
    if distance < -MIN_STEP_MM:
        print("キューブが想定より近いため、位置を合わせ直します。")
        return None
    # 接触でキューブが前へずれても、キューブ全体が机の上に収まる余裕を取る。
    cube_margin = CARRY_EDGE_MARGIN_MM + PICKUP_CREEP_MM
    if min(table.clearances(face.center)) <= cube_margin:
        raise RuntimeError("キューブが机の端に近いため、持ち上げ動作を中止しました。")
    _require_pickup_room(table, inset, state, max(0.0, distance) + PICKUP_CREEP_MM)
    if distance > 0.0:
        state = _advance_step(robot, read, state, distance, speed=PICKUP_SPEED_MMPS)
    _require_pickup_room(table, inset, state, PICKUP_CREEP_MM)

    drive_map.set_status("Raising lift")
    # フォークがキューブの下に入り込むよう、上昇と短い前進を重ねる。
    robot.set_lift_height(MAX_LIFT_HEIGHT.mm, duration=PICKUP_LIFT_SECONDS)
    _advance_step(robot, read, state, PICKUP_CREEP_MM, speed=PICKUP_SPEED_MMPS)
    _wait_for_lift(robot, read, MAX_LIFT_HEIGHT.mm)
    drive_map.set_status("Checking cube on lift")
    for height, angles in PICKUP_CHECK_HEIGHTS:
        if height != MAX_LIFT_HEIGHT.mm:
            robot.set_lift_height(height, duration=PICKUP_LIFT_SECONDS)
            _wait_for_lift(robot, read, height)
        for angle in angles:
            robot.set_head_angle(radians(angle))
            if _confirm_pickup(read, drive_map):
                return height
    return None


def _require_pickup_room(table, inset, state, distance):
    clearance = table.approaching_edge(state.position, state.heading_deg, inset_mm=inset)
    if clearance.travel_mm <= distance + STOP_MARGIN_MM:
        raise RuntimeError("机の端までの余裕が足りず、キューブに接触できません。")


def _wait_for_lift(robot, read, height):
    deadline = monotonic() + ACTUATOR_TIMEOUT_SECONDS
    while True:
        state = read()
        if abs(robot.lift_position.height.mm - height) <= LIFT_TOLERANCE_MM:
            return state
        if monotonic() >= deadline:
            raise RuntimeError("リフトが目標の高さに到達しませんでした。")


def _deliver_cube(
    robot, read, drive_map, inset, goal, carry_height, *,
    motion_is_clear=None, read_after_drop=None,
):
    table = drive_map.table

    def require_clear(position, heading, **motion):
        if motion_is_clear is not None and not motion_is_clear(position, heading, **motion):
            raise DeliveryPathBlocked("別のキューブやポーンが設置経路に入りました。")

    def read_carrying():
        current = read()
        if not _carry_pose_is_clear(table, inset, current.position, current.heading_deg):
            raise RuntimeError("運搬中に機体またはキューブが机の端に近づきすぎました。")
        current_lift = robot.lift_position.height.mm
        if current_lift < carry_height - 38.0:
            raise RuntimeError(
                "運搬中にリフトの高さが下がったため停止しました。"
                f" (現在={current_lift:.1f}mm / 基準={carry_height:.1f}mm)"
            )
        require_clear(current.position, current.heading_deg)
        return current

    state = read_carrying()
    route = _delivery_route(table, inset, state, goal, motion_is_clear=motion_is_clear)
    if route is None:
        if motion_is_clear is not None:
            raise DeliveryPathBlocked("障害物や机の縁を避けて設置できる経路がありません。")
        start_clearance = min(table.clearances(state.position))
        goal_clearance = min(table.clearances(goal))
        raise RuntimeError(
            "旋回・設置・後退に必要な余裕を確保できません。"
            f"机の縁までの距離は持ち上げ位置で{start_clearance:.0f} mm、Goalで{goal_clearance:.0f} mmです。"
        )

    drive_map.set_status("Carrying cube to Goal")
    if route.backoff_mm:
        require_clear(state.position, state.heading_deg, distance=-route.backoff_mm - STOP_MARGIN_MM)
        state = _advance_step(robot, read_carrying, state, route.backoff_mm, speed=-FORWARD_SPEED_MMPS)
    for waypoint in route.waypoints:
        state = _move_carrying(robot, read_carrying, state, table, inset, waypoint, require_clear=require_clear)
    if dist(_ahead(state.position, state.heading_deg, CARRY_OFFSET_MM), route.placement) > MIN_STEP_MM:
        state = _move_carrying(
            robot, read_carrying, state, table, inset, route.placement,
            stop_short=CARRY_OFFSET_MM, require_clear=require_clear,
        )

    state = read_carrying()
    if dist(_ahead(state.position, state.heading_deg, CARRY_OFFSET_MM), goal) > GOAL_TOLERANCE_MM:
        raise RuntimeError("キューブをGoalの位置に合わせられませんでした。")
    if not _has_put_down_room(table, inset, state.position, state.heading_deg):
        raise RuntimeError("Goalでキューブを下ろしたあとに後退する余裕がありません。")
    require_clear(
        state.position, state.heading_deg,
        distance=-PUT_DOWN_BACKOFF_MM - STOP_MARGIN_MM, carrying=False,
    )

    drive_map.set_status("Setting cube down at Goal")
    robot.set_lift_height(MIN_LIFT_HEIGHT.mm)
    read_after_drop = read_after_drop or read
    state = _wait_for_lift(robot, read_after_drop, MIN_LIFT_HEIGHT.mm)
    if motion_is_clear is None or motion_is_clear(
        state.position, state.heading_deg, distance=-PUT_DOWN_BACKOFF_MM - STOP_MARGIN_MM,
        carrying=False,
    ):
        state = _advance_step(
            robot, read_after_drop, state, PUT_DOWN_BACKOFF_MM, speed=-FORWARD_SPEED_MMPS
        )
    drive_map.set_status("Cube delivered to Goal")
    print("Goalの位置でリフトを下ろしました。")
    return state


def _delivery_route(table, inset, state, goal, *, motion_is_clear=None):
    lifted_center = _ahead(state.position, state.heading_deg, CARRY_OFFSET_MM)
    if dist(lifted_center, goal) <= MIN_STEP_MM and _delivery_site_is_clear(
        table, inset, state.position, state.heading_deg, motion_is_clear
    ):
        return DeliveryRoute(goal)

    center = rotate_point(((table.u_min + table.u_max) / 2, (table.v_min + table.v_max) / 2), table.angle_deg)
    starts = [(state.position, state.heading_deg, (), 0.0)]
    # 端を向いたまま拾った場合は、キューブを振り回す前に真後ろへ下がる。
    for distance in (30.0, 60.0, 90.0):
        end = _ahead(state.position, state.heading_deg, -(distance + STOP_MARGIN_MM))
        if not _carry_pose_is_clear(table, inset, end, state.heading_deg):
            break
        if motion_is_clear is not None and not motion_is_clear(
            state.position, state.heading_deg, distance=-distance - STOP_MARGIN_MM
        ):
            break
        starts.append((_ahead(state.position, state.heading_deg, -distance), state.heading_deg, (), distance))
    for position, heading, _, backoff in tuple(starts):
        if dist(position, center) > MIN_STEP_MM and _carry_leg_is_clear(
            table, inset, position, heading, center, motion_is_clear=motion_is_clear
        ):
            starts.append((center, _bearing(position, center), (center,), backoff))

    # 正確なGoalを優先し、制動用の余裕が取れない時だけ許容誤差内で内側を試す。
    placements = [goal]
    goal_u, goal_v = rotate_point(goal, -table.angle_deg)
    edge_margin = CARRY_EDGE_MARGIN_MM + STOP_MARGIN_MM + 1.0
    inner_u = max(table.u_min + edge_margin, min(goal_u, table.u_max - edge_margin))
    inner_v = max(table.v_min + edge_margin, min(goal_v, table.v_max - edge_margin))
    inner_goal = rotate_point((inner_u, inner_v), table.angle_deg)
    adjustment = dist(goal, inner_goal)
    if adjustment > 0.1:
        heading = _bearing(goal, inner_goal)
        for distance in sorted({min(adjustment, GOAL_ADJUSTMENT_MM / 2), min(adjustment, GOAL_ADJUSTMENT_MM)}):
            placements.append(_ahead(goal, heading, distance))

    for placement in placements:
        for position, heading, prefix, backoff in starts:
            approach = _delivery_approach(
                table, inset, position, heading, placement, motion_is_clear=motion_is_clear
            )
            if approach is not None:
                return DeliveryRoute(placement, prefix + approach, backoff)
    if dist(lifted_center, goal) <= GOAL_TOLERANCE_MM and _delivery_site_is_clear(
        table, inset, state.position, state.heading_deg, motion_is_clear
    ):
        return DeliveryRoute(lifted_center)
    return None


def _delivery_approach(table, inset, position, heading, goal, *, motion_is_clear=None):
    if (dist(_ahead(position, heading, CARRY_OFFSET_MM), goal) <= MIN_STEP_MM
            and _delivery_site_is_clear(table, inset, position, heading, motion_is_clear)):
        return ()

    direct_heading = _bearing(position, goal)
    if dist(position, goal) > CARRY_OFFSET_MM + MIN_STEP_MM:
        destination = _ahead(goal, direct_heading, -CARRY_OFFSET_MM)
        if (
            _carry_leg_is_clear(
                table, inset, position, heading, destination, motion_is_clear=motion_is_clear
            )
            and _delivery_site_is_clear(table, inset, destination, direct_heading, motion_is_clear)
        ):
            return ()

    # 直行できない場合は、斜めを含めて設置時の向きと進入距離を試す。
    candidates = []
    for offset in range(0, 360, 5):
        arrival_heading = table.angle_deg + offset
        destination = _ahead(goal, arrival_heading, -CARRY_OFFSET_MM)
        if not _delivery_site_is_clear(table, inset, destination, arrival_heading, motion_is_clear):
            continue
        for approach_distance in (30.0, CARRY_STEP_MM):
            approach = _ahead(destination, arrival_heading, -approach_distance)
            first_heading = _bearing(position, approach) if dist(position, approach) > MIN_STEP_MM else heading
            if _carry_leg_is_clear(
                table, inset, approach, first_heading, destination, motion_is_clear=motion_is_clear
            ) and _carry_leg_is_clear(
                table, inset, position, heading, approach, motion_is_clear=motion_is_clear
            ):
                candidates.append((dist(position, approach) + approach_distance, approach))
    if candidates:
        _, approach = min(candidates)
        return (approach,)
    return None


def _move_carrying(robot, read, state, table, inset, target, *, require_clear, stop_short=0.0):
    tolerance = PRECISE_TURN_TOLERANCE_DEG if stop_short else TURN_TOLERANCE_DEG
    while True:
        # 制動後の車体位置と向きから、次の旋回が必要かを見直す。
        for attempt in range(CARRY_TURN_ATTEMPTS + 1):
            remaining = dist(state.position, target) - stop_short
            if remaining <= MIN_STEP_MM:
                return state
            heading = _bearing(state.position, target)
            error = angle_difference(heading, state.heading_deg)
            if abs(error) <= (tolerance if attempt == 0 else CARRY_MAX_HEADING_ERROR_DEG):
                break
            if attempt == CARRY_TURN_ATTEMPTS:
                raise RuntimeError(f"運搬中に目標へ向きを合わせられませんでした。残り角度 {error:+.1f}°。")
            if not _carry_turn_is_clear(table, inset, state.position, state.heading_deg, heading):
                if stop_short:
                    return state
                raise RuntimeError("机の端に近く、運搬中に安全に旋回できません。")
            require_clear(state.position, state.heading_deg, turn_to=heading)
            speed = TURN_SPEED if attempt == 0 else CARRY_CORRECTION_TURN_SPEED_MMPS
            state = _turn_toward(robot, read, state, table, inset, heading, tolerance=tolerance, speed=speed)

        cube = _ahead(state.position, state.heading_deg, CARRY_OFFSET_MM)
        robot_room = table.approaching_edge(state.position, state.heading_deg, inset_mm=inset).travel_mm
        cube_room = table.approaching_edge(cube, state.heading_deg, inset_mm=CARRY_EDGE_MARGIN_MM).travel_mm
        step = min(CARRY_STEP_MM, remaining, min(robot_room, cube_room) - STOP_MARGIN_MM)
        if step < MIN_STEP_MM:
            if stop_short:
                return state
            raise RuntimeError("運搬中に前方の余裕が足りなくなりました。")
        require_clear(state.position, state.heading_deg, distance=step + STOP_MARGIN_MM)
        state = _advance_step(robot, read, state, step)


def _carry_leg_is_clear(table, inset, position, heading, destination, *, motion_is_clear=None):
    if dist(position, destination) <= MIN_STEP_MM:
        return _carry_pose_is_clear(table, inset, position, heading) and (
            motion_is_clear is None or motion_is_clear(position, heading)
        )
    arrival_heading = _bearing(position, destination)
    end = _ahead(destination, arrival_heading, STOP_MARGIN_MM)
    return (
        _carry_turn_is_clear(table, inset, position, heading, arrival_heading)
        and _carry_pose_is_clear(table, inset, end, arrival_heading)
        and (
            motion_is_clear is None or (
                motion_is_clear(position, heading, turn_to=arrival_heading)
                and motion_is_clear(position, arrival_heading, distance=dist(position, end))
            )
        )
    )


def _carry_turn_is_clear(table, inset, position, heading, target_heading):
    turn = angle_difference(target_heading, heading)
    # 旋回中にキューブが通る弧も確認する。10°間隔の間は停止余裕に収まる。
    samples = max(1, ceil(abs(turn) / 10.0))
    return all(_carry_pose_is_clear(table, inset, position, heading + turn * i / samples)
               for i in range(samples + 1))


def _carry_pose_is_clear(table, inset, position, heading):
    return (min(table.clearances(position)) > inset
            and min(table.clearances(_ahead(position, heading, CARRY_OFFSET_MM))) > CARRY_EDGE_MARGIN_MM)


def _has_put_down_room(table, inset, position, heading):
    retreat = _ahead(position, heading, -(PUT_DOWN_BACKOFF_MM + STOP_MARGIN_MM))
    return min(table.clearances(retreat)) > inset


def _delivery_site_is_clear(table, inset, position, heading, motion_is_clear):
    return _has_put_down_room(table, inset, position, heading) and (
        motion_is_clear is None or (
            motion_is_clear(position, heading)
            and motion_is_clear(
                position, heading, distance=-PUT_DOWN_BACKOFF_MM - STOP_MARGIN_MM, carrying=False
            )
        )
    )


def _ahead(position, heading, distance):
    dx, dy = heading_vector(heading)
    return (position[0] + distance * dx, position[1] + distance * dy)


def _fresh_cube_frames(read, drive_map, timeout):
    started_at = last_frame_at = monotonic()
    while True:
        state = read()
        now = monotonic()
        if now - started_at >= timeout:
            yield state, None
            return
        _, frame = drive_map.cube_frame()
        if frame is None or frame.received_at <= max(last_frame_at, now - 2.0):
            continue
        last_frame_at = frame.received_at
        yield state, frame


def _confirm_pickup(read, drive_map):
    for _, frame in _fresh_cube_frames(read, drive_map, PICKUP_CHECK_SECONDS):
        if frame is None:
            return False
        # ヘッドが上を向くまで待ち、機体のすぐ前の机上に残ったキューブを除く。
        if frame.pitch_rad + frame.body_pitch_rad >= PICKUP_CHECK_MIN_PITCH_RAD and frame.boxes:
            return True
    return False


def _observe_marker(read, drive_map, detect, cube, *, expected_face=None, cube_type=None):
    previous_face = None
    for state, frame in _fresh_cube_frames(read, drive_map, MARKER_TIMEOUT_SECONDS):
        if frame is None:
            return state, None
        candidates = []
        for marker in detect(frame):
            x, y, z = marker.position
            if marker.cube is None or abs(marker.normal[2]) > 0.25 or not 10.0 < z < 37.0:
                continue
            if cube_type is not None and marker.cube != cube_type:
                continue
            # 側面中央から法線と逆向きに半辺長を足すとキューブ中心になる。
            dx, dy = rotate_point((x, y), state.heading_deg)
            heading = state.heading_deg + degrees(marker.facing)
            nx, ny = heading_vector(heading)
            if -(dx * nx + dy * ny) < 0.3 * dist((0.0, 0.0), (dx, dy)):
                continue
            center = (state.position[0] + dx - nx * POWER_CUBE_SIDE_MM / 2,
                      state.position[1] + dy - ny * POWER_CUBE_SIDE_MM / 2)
            if dist(center, cube) > MARKER_CUBE_MATCH_MM or min(drive_map.table.clearances(center)) <= 0:
                continue
            face = CubeFace(marker.cube, center, heading)
            if expected_face is None or _same_cube_face(face, expected_face):
                candidates.append(face)

        # 2枚の新しい画像で同じ側面が確認できてから走行に使う。
        if previous_face is not None:
            for face in candidates:
                if _same_cube_face(face, previous_face):
                    center = tuple((current + previous) / 2
                                   for current, previous in zip(face.center, previous_face.center))
                    heading_delta = angle_difference(face.outward_heading, previous_face.outward_heading)
                    heading = previous_face.outward_heading + heading_delta / 2
                    return state, CubeFace(face.cube_type, center, heading)
        previous_face = min(candidates, key=lambda face: dist(face.center, cube), default=None)


def _same_cube_face(face, other):
    return (face.cube_type == other.cube_type
            and dist(face.center, other.center) <= 20.0
            and abs(angle_difference(face.outward_heading, other.outward_heading)) <= 20.0)


def _front_route(table, inset, start, front, cube):
    if dist(start, front) <= FRONT_WAYPOINT_TOLERANCE_MM:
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
        depth = POWER_CUBE_SIDE_MM * focal_y * top_forward * bottom_forward / (y2 - y1)
        center_forward = (top_forward + bottom_forward) / 2
        lateral = (width / 2 - (x1 + x2) / 2) * depth / (focal_x * center_forward)
        dx, dy = rotate_point((CAMERA_FORWARD_MM + depth + POWER_CUBE_SIDE_MM / 2, lateral), state.heading_deg)
        yield state.position[0] + dx, state.position[1] + dy
