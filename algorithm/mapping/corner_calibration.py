"""机の角（正面の辺2点＋左側の辺1点）に段差センサーを当てて位置と角度を補正する。"""

from dataclasses import dataclass
from functools import partial
from math import atan2, degrees, dist
from time import monotonic

from algorithm.mapping.drive_limits import heading_vector, rotate_point
from algorithm.mapping.measurement_geometry import angle_error
from algorithm.mapping.measurement_motion import SENSOR_FORWARD_MM, MeasurementMotion
from algorithm.pawn_avoidance import HALF_WIDTH_MM, PAWN_CLEARANCE_MM


PREFERRED_CORNER_MARGIN_MM = 150.0
MIN_CORNER_EXTRA_MM = 45.0
SAFE_TARGET_EXTRA_MM = 25.0
MAX_EDGE_SHIFT_MM = 120.0
MAX_CALIBRATION_SCAN_MM = 950.0
MAX_CALIBRATION_SCAN_SECONDS = 65.0
MAX_ANGLE_CORRECTION_DEG = 25.0
FRONT_SECOND_BACKOFF_MM = 75.0
FRONT_LATERAL_STEP_MM = 70.0
CLIFF_CLEAR_BACKOFF_MM = 45.0
PAWN_CORRIDOR_MARGIN_MM = 12.0
FINAL_APPROACH_THRESHOLD_MM = 15.0
MAX_FINAL_APPROACH_MM = 90.0
FINAL_ADJUST_DEADBAND_MM = 5.0
MAX_FINAL_ADJUST_MM = 45.0


@dataclass(frozen=True)
class CornerStart:
    number: int
    position: tuple[float, float]
    heading_deg: float
    front_edge_mm: float
    left_edge_mm: float
    margin_mm: float


def corner_start_poses(table, inset_mm):
    """各角の内側に、正面辺に対して外向きの初期姿勢を1つずつ作る。"""
    max_half = min(table.width, table.depth) / 2.0 - 10.0
    if max_half <= inset_mm + SAFE_TARGET_EXTRA_MM:
        raise ValueError("机が狭いため、四隅に安全な初期位置を設定できません。")
    min_margin = inset_mm + MIN_CORNER_EXTRA_MM
    margin = min(max_half, max(PREFERRED_CORNER_MARGIN_MM, min_margin))

    # 各初期方位を基準にすると、正面と左の辺はどちらも座標の最大側にある。
    edge_limits = (
        (table.u_max, table.v_max),
        (table.v_max, -table.u_min),
        (-table.u_min, -table.v_min),
        (-table.v_min, table.u_max),
    )
    corners = []
    for index, (front_edge, left_edge) in enumerate(edge_limits):
        heading = _wrap_deg(table.angle_deg + 90.0 * index)
        position = rotate_point((front_edge - margin, left_edge - margin), heading)
        corners.append(CornerStart(index + 1, position, heading, front_edge, left_edge, margin))
    return tuple(corners)


def clamp_safe_target(point, table, inset_mm):
    """目標座標が机の安全エリア内に収まるようクランプする。"""
    min_clear = inset_mm + SAFE_TARGET_EXTRA_MM
    u, v = rotate_point(point, -table.angle_deg)
    u = min(table.u_max - min_clear, max(table.u_min + min_clear, u))
    v = min(table.v_max - min_clear, max(table.v_min + min_clear, v))
    return rotate_point((u, v), table.angle_deg)


def calibrate_at_corner(
    robot,
    read_mapped,
    adjust_map_transform,
    drive_map,
    inset_mm,
    *,
    corner,
    get_target_pos=None,
    pawns=(),
    initial=False,
):
    """
    選んだ角の正面の辺2点と左の辺1点で、角度と位置を補正して、
    目標位置（起動時は手置き位置）と正面方位へ整列する。
    成功時は確定した目標位置 (x, y)、スキップ時は None を返す。
    """
    table = drive_map.table
    front_heading = corner.heading_deg
    left_heading = _wrap_deg(front_heading + 90.0)
    right_heading = _wrap_deg(front_heading - 90.0)
    backoff_mm = max(inset_mm + 20.0, corner.margin_mm - drive_map.sensor_forward_mm)

    def current_target():
        raw_target = corner.position if get_target_pos is None else get_target_pos()
        return clamp_safe_target(raw_target, table, inset_mm)

    state = read_mapped()
    if state.cliff_detected:
        print("⚠️ 段差を検知しているため3点タッチ位置補正をスキップします。")
        return None

    if pawns and _pawns_block_corner_calibration(
        state.position, corner, pawns
    ):
        print("⚠️ 角付近にポーンがあるため3点タッチ位置補正をスキップします。")
        return None

    sensor_delta = drive_map.sensor_forward_mm - SENSOR_FORWARD_MM
    motion = MeasurementMotion(robot, read_mapped)
    probe = partial(
        motion.probe,
        max_distance_mm=MAX_CALIBRATION_SCAN_MM,
        timeout_seconds=MAX_CALIBRATION_SCAN_SECONDS,
    )

    phase = "起動前" if initial else "帰還時"
    print(f"🧭 [{phase}] 初期位置{corner.number}の角（正面2点→左1点）で位置・角度を補正します...")

    # --- 1. 正面の辺 1点目 (p1) ---
    if abs(angle_error(front_heading, state.heading_deg)) > 1.5:
        motion.rotate_to(front_heading)
    p1 = _adjust_sensor_offset(probe(front_heading), front_heading, sensor_delta)
    _wait_still(read_mapped, 0.20)

    # 少し後退して右（机の内側方向）へ70mmずれ、正面の辺 2点目 (p2) を測る
    motion.move(front_heading, -FRONT_SECOND_BACKOFF_MM, position_tolerance=3.0)
    motion.rotate_to(right_heading)
    motion.move(right_heading, FRONT_LATERAL_STEP_MM, position_tolerance=3.0)
    motion.rotate_to(front_heading)
    p2 = _adjust_sensor_offset(probe(front_heading), front_heading, sensor_delta)
    _wait_still(read_mapped, 0.25)

    # --- 2. p2→p1 の向きから角度ズレ (d_rot) を計算して補正 ---
    measured_v_deg = degrees(atan2(p1[1] - p2[1], p1[0] - p2[0]))
    d_rot = angle_error(left_heading, measured_v_deg)
    if dist(p1, p2) < 40.0 or abs(d_rot) > MAX_ANGLE_CORRECTION_DEG:
        print("⚠️ 正面の2点から机の辺の向きを確定できませんでした。")
        if initial:
            motion.move(read_mapped().heading_deg, -CLIFF_CLEAR_BACKOFF_MM)
            return None
        d_rot = 0.0
    elif abs(d_rot) > 0.3:
        adjust_map_transform(d_rot=d_rot, pivot_mapped=p2)

    # --- 3. 角度補正後の p2 から正面方向 (u) のズレを補正 ---
    u_meas, _ = rotate_point(p2, -front_heading)
    du = corner.front_edge_mm - u_meas
    if abs(du) > MAX_EDGE_SHIFT_MM:
        print(
            f"⚠️ 正面辺のズレ({du:+.1f}mm)が大きすぎるため誤検知とみなし補正を中断します。"
        )
        motion.move(read_mapped().heading_deg, -backoff_mm)
        return None

    dx_u, dy_u = rotate_point((du, 0.0), front_heading)
    adjust_map_transform(dx=dx_u, dy=dy_u)

    # まず今の向きのまま段差から安全に離脱し、正しい正面方位へ向き直してから目標ラインへ下がる
    cur_heading = read_mapped().heading_deg
    motion.move(cur_heading, -CLIFF_CLEAR_BACKOFF_MM, position_tolerance=3.0)
    motion.rotate_to(front_heading)

    target_pos = current_target()
    u_target, _ = rotate_point(target_pos, -front_heading)
    u_now, _ = rotate_point(_wait_still(read_mapped, 0.15).position, -front_heading)
    delta_u = u_target - u_now
    if abs(delta_u) > 3.0:
        motion.move(front_heading, delta_u, position_tolerance=2.0)

    # --- 4. 左側の辺 (v = v_max) を検知して v 方向のズレを補正 ---
    motion.rotate_to(left_heading)
    left_edge = _adjust_sensor_offset(probe(left_heading), left_heading, sensor_delta)
    _wait_still(read_mapped, 0.25)
    _, v_meas = rotate_point(left_edge, -front_heading)
    dv = corner.left_edge_mm - v_meas

    if abs(dv) > MAX_EDGE_SHIFT_MM:
        print(
            f"⚠️ 左辺のズレ({dv:+.1f}mm)が大きすぎるため誤検知とみなしv方向補正を中断します。"
        )
        motion.move(left_heading, -backoff_mm)
        motion.rotate_to(front_heading)
        return None

    dx_v, dy_v = rotate_point((0.0, dv), front_heading)
    adjust_map_transform(dx=dx_v, dy=dy_v)

    # 完全に確定した目標位置 (u_target, v_target) のラインまで後退する
    target_pos = current_target()
    u_target, v_target = rotate_point(target_pos, -front_heading)
    _, v_after_probe = rotate_point(_wait_still(read_mapped, 0.15).position, -front_heading)
    retreat_v = max(inset_mm + 15.0, v_after_probe - v_target)
    motion.move(left_heading, -retreat_v, position_tolerance=2.0)

    # --- 5. 正面方位へ整列し、ズレが残っていれば前進アプローチまたは前後微調整で詰める ---
    motion.rotate_to(front_heading)
    pos_now = _wait_still(read_mapped, 0.15).position
    remaining = dist(pos_now, target_pos)
    if FINAL_APPROACH_THRESHOLD_MM < remaining <= MAX_FINAL_APPROACH_MM:
        heading_to_target = degrees(
            atan2(target_pos[1] - pos_now[1], target_pos[0] - pos_now[0])
        )
        motion.rotate_to(heading_to_target)
        pos_now = _wait_still(read_mapped, 0.10).position
        move_dist = dist(pos_now, target_pos)
        if move_dist > 5.0:
            motion.move(heading_to_target, move_dist, position_tolerance=2.0)
        motion.rotate_to(front_heading)
    else:
        u_final, _ = rotate_point(pos_now, -front_heading)
        u_err = u_target - u_final
        if FINAL_ADJUST_DEADBAND_MM < abs(u_err) <= MAX_FINAL_ADJUST_MM:
            motion.move(front_heading, u_err, position_tolerance=2.0)
            motion.rotate_to(front_heading)

    final_state = _wait_still(read_mapped, 0.15)
    u_end, v_end = rotate_point(final_state.position, -front_heading)
    err_mm = dist(final_state.position, target_pos)
    print(
        f"✅ [{phase}] 位置・角度補正完了: "
        f"角度 {d_rot:+.1f}° / 正面 {du:+.1f}mm / 左 {dv:+.1f}mm"
    )
    print(
        f"   現在地: 正面辺から {corner.front_edge_mm - u_end:.0f}mm / "
        f"左辺から {corner.left_edge_mm - v_end:.0f}mm (目標との誤差 {err_mm:.1f}mm)"
    )
    return target_pos


def _wait_still(read_mapped, seconds):
    deadline = monotonic() + seconds
    state = read_mapped()
    while monotonic() < deadline:
        state = read_mapped()
    return state


def _adjust_sensor_offset(edge_point, heading_deg, sensor_delta_mm):
    if abs(sensor_delta_mm) < 1e-6:
        return edge_point
    dx, dy = heading_vector(heading_deg)
    return (
        edge_point[0] + sensor_delta_mm * dx,
        edge_point[1] + sensor_delta_mm * dy,
    )


def _pawns_block_corner_calibration(position, corner, pawns):
    """現在地→正面辺(2点分)、後退後→左辺の移動帯にポーンがあるか調べる。"""
    u_cur, v_cur = rotate_point(position, -corner.heading_deg)
    u_after_back = corner.front_edge_mm - corner.margin_mm
    left_target = corner.left_edge_mm - corner.margin_mm
    corridor_half = HALF_WIDTH_MM + PAWN_CLEARANCE_MM + PAWN_CORRIDOR_MARGIN_MM

    for pawn in pawns:
        pu, pv = rotate_point(pawn, -corner.heading_deg)
        if min(u_cur, u_after_back) - 40.0 <= pu <= corner.front_edge_mm + 20.0:
            if (v_cur - FRONT_LATERAL_STEP_MM - corridor_half) <= pv <= (v_cur + corridor_half):
                return True
        if min(v_cur - FRONT_LATERAL_STEP_MM, left_target) - 40.0 <= pv <= corner.left_edge_mm + 20.0:
            if abs(pu - u_after_back) <= corridor_half:
                return True
    return False


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0
