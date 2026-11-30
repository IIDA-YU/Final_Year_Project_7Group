"""学習マップ上でスタート↔ゴールを往復し、角3点タッチで自己位置補正しながら走行する。"""

from dataclasses import replace
from math import atan2, cos, degrees, dist, radians, sin
import random
from time import monotonic

from algorithm.mapped_driving import (
    MIN_PROGRESS_MM,
    MIN_SENSOR_CLEARANCE_MM,
    PROGRESS_CHECK_SECONDS,
    STOP_MARGIN_MM,
    TURN_MARGIN_MM,
    _VisionPause,
    _wait_for_vision,
)
from algorithm.mapping.corner_calibration import calibrate_at_corner, corner_start_pose
from algorithm.mapping.drive_limits import rotate_point
from algorithm.mapping.drive_map import PAWN_MERGE_DISTANCE_MM
from algorithm.pawn_avoidance import (
    FRONT_MM,
    PAWN_CLEARANCE_MM,
    blocking_pawn,
    pawn_clearance,
    turn_clears_pawns,
)
from algorithm.pawn_confirmation import PawnConfirmation
from algorithm.table_roaming import (
    angle_difference,
    drive_in_background,
    turn_in_place,
    wait_for_braking,
)
from camera.pawn_detection import MAX_FRAME_AGE_SECONDS, PAWN_RADIUS_MM


FORWARD_SPEED_MMPS = 42.0
ESCAPE_SPEED_MMPS = 28.0
ESCAPE_DISTANCE_MM = 40.0
ESCAPE_TIMEOUT_SECONDS = 3.0
MAX_CONSECUTIVE_ESCAPES = 3
STEP_DISTANCE_MM = 48.0
EDGE_STOP_MARGIN_MM = 15.0
MIN_STEP_TRAVEL_MM = EDGE_STOP_MARGIN_MM + 13.0
RELAXED_MIN_TRAVEL_MM = EDGE_STOP_MARGIN_MM + 3.0
GOAL_RADIUS_MM = 55.0
CORNER_CALIBRATE_MATCH_MM = 85.0
# None = 初期位置へ戻ったら完全停止（Space / Enter / マップ左クリックで再出発）
# 数値（例: 3.0）= 指定秒数だけ一時停止してから自動で再出発
RETURN_PAUSE_SECONDS = None
EXPLORATION_RATE = 0.12
PAWN_PLAN_EXTRA_MM = 6.0
OBSTACLE_MARK_RADIUS_MM = 38.0
MAX_ALT_TURN_DEG = 220.0


def drive_with_pheromones(robot, drive_map, pheromone_field, *, pawn_camera=None):
    def drive(robot, read):
        try:
            _navigate(
                robot,
                read,
                drive_map,
                pheromone_field,
                pawn_camera=pawn_camera,
            )
        finally:
            drive_map.pause()

    return drive_in_background(robot, drive)


def _navigate(robot, read, drive_map, pheromone_field, *, pawn_camera=None):
    table = drive_map.table
    inset = MIN_SENSOR_CLEARANCE_MM + drive_map.sensor_forward_mm + TURN_MARGIN_MM
    default_corner_pos, front_heading, _, _, _ = corner_start_pose(
        table, inset, drive_map.sensor_forward_mm
    )
    home_pos = default_corner_pos

    tx = 0.0
    ty = 0.0
    rotation = 0.0
    initialized = False
    initial_raw_pos = None
    last_frame = None
    vision_enabled = False
    pose_frame = None
    confirmation = PawnConfirmation()

    def align_position(position):
        rx, ry = rotate_point(position, rotation)
        return rx + tx, ry + ty

    def adjust_map_transform(*, dx=0.0, dy=0.0, d_rot=0.0, pivot_mapped=None):
        nonlocal tx, ty, rotation
        if abs(d_rot) > 1e-6:
            if pivot_mapped is not None:
                px, py = pivot_mapped
                rx, ry = rotate_point((tx - px, ty - py), d_rot)
                tx = px + rx
                ty = py + ry
            rotation += d_rot
        tx += dx
        ty += dy

    def vision_ready():
        return not vision_enabled or (
            last_frame is not None
            and monotonic() - last_frame.received_at <= MAX_FRAME_AGE_SECONDS
            and not confirmation.waiting
        )

    def on_vision_stop():
        confirmation.stopped(monotonic())

    def _init_from_state(state):
        nonlocal tx, ty, rotation, initialized, initial_raw_pos, pose_frame
        initial_raw_pos = state.position
        rotation = front_heading - state.heading_deg
        rx, ry = rotate_point(state.position, rotation)
        tx = default_corner_pos[0] - rx
        ty = default_corner_pos[1] - ry
        pose_frame = state.pose_frame
        initialized = True

    def read_for_calibration():
        """3点タッチ補正中用の状態読み取り（段差は例外にせずMeasurementMotionへ渡す）。"""
        state = read()
        if not initialized:
            _init_from_state(state)

        position = align_position(state.position)
        heading = state.heading_deg + rotation
        drive_map.record_pose(position, heading)
        return replace(state, position=position, heading_deg=heading)

    def flush_vision_after_calibration():
        """補正中に溜まったカメラフレームとポーン確認状態をリセットする。"""
        nonlocal last_frame, vision_enabled
        confirmation.cancel()
        if pawn_camera is not None:
            vision_enabled, frames = pawn_camera.read_frames()
            if vision_enabled and frames:
                for frame in frames:
                    if frame.pose_frame == pose_frame:
                        last_frame = frame
            elif not vision_enabled:
                last_frame = None

    def read_aligned():
        nonlocal vision_enabled, last_frame
        state = read()
        if not initialized:
            _init_from_state(state)

        position = align_position(state.position)
        heading = state.heading_deg + rotation
        drive_map.record_pose(position, heading)

        if state.cliff_detected:
            drive_map.record_cliff(position, heading)
            raise RuntimeError(
                "走行中に段差を検知しました。マップとCozmoの位置を確認してください。"
            )

        sensor = drive_map.sensor_position(position, heading)
        if min(table.clearances(sensor)) <= MIN_SENSOR_CLEARANCE_MM + STOP_MARGIN_MM:
            raise RuntimeError(
                "センサーが机の端に近づきすぎました。マップとCozmoの位置を確認してください。"
            )

        pawns = drive_map.pawn_positions()

        if pawn_camera is not None:
            vision_enabled, frames = pawn_camera.read_frames()
            now = monotonic()
            confirmation.expire(now)
            if not vision_enabled:
                last_frame = None
                confirmation.cancel()
            for frame in frames:
                if frame.pose_frame != pose_frame:
                    continue
                last_frame = frame
                if (
                    not confirmation.waiting
                    and now - frame.received_at > MAX_FRAME_AGE_SECONDS
                ):
                    continue
                points = []
                for raw_point in frame.positions:
                    point = align_position(raw_point)
                    if min(table.clearances(point)) >= -PAWN_RADIUS_MM and all(
                        dist(point, known) > PAWN_MERGE_DISTANCE_MM
                        for known in pawns
                    ):
                        points.append(point)
                points.sort(key=lambda point: dist(point, position))
                confirmed = confirmation.observe(points, frame.received_at, now)
                if confirmed:
                    drive_map.record_pawns(confirmed)
                    for px, py in confirmed:
                        pheromone_field.mark_obstacle(
                            px, py, radius_mm=OBSTACLE_MARK_RADIUS_MM
                        )
                    pawns = drive_map.pawn_positions()

        return replace(state, position=position, heading_deg=heading)

    def read_turn():
        state = read_aligned()
        if not vision_ready():
            raise _VisionPause(state)
        return state

    # --- 起動前：動き出す前に角の3点タッチで現在地・角度を合わせ、手置き位置へ戻る ---
    calibrated_home = calibrate_at_corner(
        robot,
        read_for_calibration,
        adjust_map_transform,
        drive_map,
        inset,
        get_target_pos=lambda: (
            align_position(initial_raw_pos)
            if initial_raw_pos is not None
            else default_corner_pos
        ),
        pawns=(),
        initial=True,
    )
    if calibrated_home is not None:
        home_pos = calibrated_home
        # デフォルトの角スタートのままなら、マップ上のS地点も手置き実測位置へ合わせる
        if dist(pheromone_field.get_start(), default_corner_pos) <= CORNER_CALIBRATE_MATCH_MM:
            pheromone_field.set_start(*home_pos)

    flush_vision_after_calibration()
    state = read_aligned()

    mission = "goal"
    path_history = [state.position]
    recent_cells = []
    waiting_logged = False
    home_parked = False
    return_paused = False
    return_resume_at = None
    consecutive_escapes = 0

    while True:
        # スタート帰還後の一時停止中（キュー詰まり防止のため状態受信は継続する）
        if return_paused:
            robot.stop_all_motors()
            resumed = pheromone_field.consume_resume_request()
            timed_out = (
                return_resume_at is not None and monotonic() >= return_resume_at
            )
            if resumed or timed_out:
                return_paused = False
                return_resume_at = None
                path_history = [state.position]
                recent_cells.clear()
                consecutive_escapes = 0
                print("🚀 最短フェロモンを辿って再びゴールへ向かいます。")
            else:
                state = read_aligned()
                continue

        state = _wait_for_vision(
            robot, read_aligned, state, vision_ready, on_vision_stop
        )

        # Hキーによる初期位置帰還＆3点タッチ整列停止モード
        returning_home = pheromone_field.is_return_home_requested()
        if not returning_home:
            if home_parked:
                print("🚀 走行を再開します。")
            home_parked = False
        elif home_parked:
            robot.stop_all_motors()
            state = read_aligned()
            continue

        pawns = drive_map.pawn_positions()
        close_pawn = _nearest_close_pawn(
            state.position, state.heading_deg, pawns, PAWN_CLEARANCE_MM + 4.0
        )
        if close_pawn is not None:
            if consecutive_escapes >= MAX_CONSECUTIVE_ESCAPES:
                raise RuntimeError(
                    "ポーンから安全距離を確保できなかったため停止しました。"
                )
            consecutive_escapes += 1
            print("⚠️ ポーンに接近したため少し退避して別ルートを探します。")
            state = _escape_from_pawn(
                robot, read_aligned, state, table, inset, close_pawn
            )
            continue

        if returning_home:
            target = home_pos
            dist_to_target = dist(state.position, target)
            if dist_to_target <= GOAL_RADIUS_MM:
                robot.stop_all_motors()
                state = wait_for_braking(read_aligned)
                calibrate_at_corner(
                    robot,
                    read_for_calibration,
                    adjust_map_transform,
                    drive_map,
                    inset,
                    get_target_pos=lambda: home_pos,
                    pawns=pawns,
                    initial=False,
                )
                flush_vision_after_calibration()
                state = read_aligned()
                print(
                    "✅ 初期位置へ正確に戻って停止しました"
                    "（Space/Enter・マップ左クリックで再開 / Qで終了）。"
                )
                home_parked = True
                path_history = [state.position]
                recent_cells.clear()
                consecutive_escapes = 0
                continue

            step_limit = min(STEP_DISTANCE_MM, max(18.0, dist_to_target - 10.0))
        else:
            target = (
                pheromone_field.get_goal()
                if mission == "goal"
                else pheromone_field.get_start()
            )
            if target is None:
                robot.stop_all_motors()
                if not waiting_logged:
                    print("📍 Cozmo Map 上を左クリックしてゴールを指定すると走行を開始します。")
                    waiting_logged = True
                state = read_aligned()
                continue
            waiting_logged = False

            dist_to_target = dist(state.position, target)
            if dist_to_target <= GOAL_RADIUS_MM:
                robot.stop_all_motors()
                path_history.append(target)
                pheromone_field.reinforce_path(path_history, layer_name=mission)
                state = wait_for_braking(read_aligned)

                if mission == "goal":
                    print("🏁 ゴール到達！スタート地点へ戻りながら最短フェロモンを強化します。")
                    mission = "home"
                else:
                    print("🏠 スタート帰還！角の3点タッチで自己位置を補正します。")
                    if dist(target, home_pos) <= CORNER_CALIBRATE_MATCH_MM:
                        calibrate_at_corner(
                            robot,
                            read_for_calibration,
                            adjust_map_transform,
                            drive_map,
                            inset,
                            get_target_pos=lambda: home_pos,
                            pawns=pawns,
                            initial=False,
                        )
                        flush_vision_after_calibration()
                        state = read_aligned()
                    mission = "goal"
                    pheromone_field.consume_resume_request()
                    return_paused = True
                    if RETURN_PAUSE_SECONDS is None:
                        return_resume_at = None
                        print(
                            "⏸️ 初期位置で停止しました。"
                            "Space/Enter（またはマップ左クリック）で次の往復へ出発、Qで終了します。"
                        )
                    else:
                        return_resume_at = monotonic() + float(RETURN_PAUSE_SECONDS)
                        print(
                            f"⏸️ 初期位置で {RETURN_PAUSE_SECONDS:.1f}秒 停止します"
                            "（Space/Enterで即出発 / Qで終了）。"
                        )

                path_history = [state.position]
                recent_cells.clear()
                consecutive_escapes = 0
                continue

            step_limit = min(STEP_DISTANCE_MM, max(18.0, dist_to_target - 15.0))

        choice = _choose_next_heading(
            table=table,
            inset=inset,
            field=pheromone_field,
            pos=state.position,
            current_heading_deg=state.heading_deg,
            target=target,
            layer_name=mission,
            pawns=pawns,
            recent_cells=recent_cells,
            step_limit_mm=step_limit,
            relaxed=False,
            direct_mode=returning_home,
        )
        if choice is None:
            step_limit = min(step_limit, 24.0)
            choice = _choose_next_heading(
                table=table,
                inset=inset,
                field=pheromone_field,
                pos=state.position,
                current_heading_deg=state.heading_deg,
                target=target,
                layer_name=mission,
                pawns=pawns,
                recent_cells=recent_cells,
                step_limit_mm=step_limit,
                relaxed=True,
                direct_mode=returning_home,
            )

        if choice is None:
            if consecutive_escapes < MAX_CONSECUTIVE_ESCAPES:
                consecutive_escapes += 1
                nearest = min(
                    pawns, key=lambda p: dist(state.position, p), default=None
                )
                print("⚠️ 旋回スペース確保のため少し退避します。")
                if nearest is not None:
                    state = _escape_from_pawn(
                        robot, read_aligned, state, table, inset, nearest
                    )
                else:
                    state = _escape_toward_center(
                        robot, read_aligned, state, table, inset
                    )
                continue

            min_clear = min(table.clearances(state.position))
            raise RuntimeError(
                "机の端やポーンを避けて進める安全な方向が見つかりませんでした。"
                f" (端までの余裕={min_clear:.0f}mm / 安全基準={inset:.0f}mm / ポーン={len(pawns)}個)"
            )

        consecutive_escapes = 0
        _, turn_plan = choice

        if turn_plan is not None:
            direction, turn_angle = turn_plan
            try:
                state = turn_in_place(
                    robot, read_turn, state, direction, turn_angle
                )
            except _VisionPause as pause:
                state = _wait_for_vision(
                    robot, read_aligned, pause.state, vision_ready, on_vision_stop
                )
                continue

        state, stepped = _advance_step(
            robot,
            read_aligned,
            state,
            table,
            inset,
            step_limit,
            get_pawns=drive_map.pawn_positions,
            vision_ready=vision_ready,
            on_vision_stop=on_vision_stop,
        )

        if stepped and not returning_home:
            path_history.append(state.position)
            cell = pheromone_field.world_to_cell(*state.position)
            if not recent_cells or recent_cells[-1] != cell:
                recent_cells.append(cell)
                recent_cells = recent_cells[-10:]
            pheromone_field.deposit_breadcrumb(
                mission, state.position[0], state.position[1], amount=0.20
            )


def _table_center(table):
    u_mid = (table.u_min + table.u_max) / 2.0
    v_mid = (table.v_min + table.v_max) / 2.0
    return rotate_point((u_mid, v_mid), table.angle_deg)


def _nearest_close_pawn(pos, heading_deg, pawns, threshold_mm):
    close = [
        (pawn_clearance(pos, heading_deg, pawn), pawn)
        for pawn in pawns
        if pawn_clearance(pos, heading_deg, pawn) <= threshold_mm
    ]
    return min(close, key=lambda item: item[0])[1] if close else None


def _escape_from_pawn(robot, read, state, table, inset, pawn):
    rel_x, _ = rotate_point(
        (pawn[0] - state.position[0], pawn[1] - state.position[1]),
        -state.heading_deg,
    )
    preferred_sign = -1.0 if rel_x >= 0.0 else 1.0
    return _move_escape(robot, read, state, table, inset, preferred_sign, pawn=pawn)


def _escape_toward_center(robot, read, state, table, inset):
    center = _table_center(table)
    rel_x, _ = rotate_point(
        (center[0] - state.position[0], center[1] - state.position[1]),
        -state.heading_deg,
    )
    preferred_sign = 1.0 if rel_x >= 0.0 else -1.0
    return _move_escape(robot, read, state, table, inset, preferred_sign, pawn=None)


def _move_escape(robot, read, state, table, inset, preferred_sign, *, pawn=None):
    chosen_sign = None
    escape_dist = 0.0
    for move_sign in (preferred_sign, -preferred_sign):
        move_heading = (
            state.heading_deg
            if move_sign > 0
            else _wrap_deg(state.heading_deg + 180.0)
        )
        avail = table.approaching_edge(
            state.position, move_heading, inset_mm=max(0.0, inset - 15.0)
        ).travel_mm
        dist_cand = min(ESCAPE_DISTANCE_MM, max(0.0, avail - 8.0))
        if dist_cand >= 10.0:
            chosen_sign = move_sign
            escape_dist = dist_cand
            break

    if chosen_sign is None:
        robot.stop_all_motors()
        return wait_for_braking(read)

    start_pos = state.position
    deadline = monotonic() + ESCAPE_TIMEOUT_SECONDS
    speed = ESCAPE_SPEED_MMPS * chosen_sign
    robot.drive_wheels(speed, speed)
    try:
        while True:
            state = read()
            if dist(state.position, start_pos) >= escape_dist:
                break
            if (
                pawn is not None
                and pawn_clearance(state.position, state.heading_deg, pawn)
                >= PAWN_CLEARANCE_MM + 14.0
            ):
                break
            if monotonic() >= deadline:
                break
    finally:
        robot.stop_all_motors()
    return wait_for_braking(read)


def _plan_safe_turn(pos, current_heading_deg, desired_heading, pawns):
    angle_diff = angle_difference(desired_heading, current_heading_deg)
    if abs(angle_diff) <= 12.0:
        return None

    direction = 1 if angle_diff >= 0 else -1
    angle = abs(angle_diff)
    if turn_clears_pawns(pos, current_heading_deg, direction, angle, pawns):
        return (direction, angle)

    alt_angle = 360.0 - angle
    if alt_angle <= MAX_ALT_TURN_DEG and turn_clears_pawns(
        pos, current_heading_deg, -direction, alt_angle, pawns
    ):
        return (-direction, alt_angle)

    return False


def _choose_next_heading(
    *,
    table,
    inset,
    field,
    pos,
    current_heading_deg,
    target,
    layer_name,
    pawns,
    recent_cells,
    step_limit_mm,
    relaxed=False,
    direct_mode=False,
):
    goal_angle = degrees(atan2(target[1] - pos[1], target[0] - pos[0]))
    dist_now = dist(pos, target)
    current_clearance = min(table.clearances(pos))
    eval_step = min(field.cell_size_mm, step_limit_mm) if relaxed else field.cell_size_mm
    min_travel = RELAXED_MIN_TRAVEL_MM if relaxed else MIN_STEP_TRAVEL_MM
    extra_clearance = 0.0 if relaxed else PAWN_PLAN_EXTRA_MM
    pawn_lookahead = step_limit_mm + FRONT_MM + (2.0 if relaxed else 6.0)

    candidate_angles = [
        _wrap_deg(goal_angle + offset)
        for offset in (
            0.0, 22.5, -22.5, 45.0, -45.0, 67.5, -67.5, 90.0, -90.0,
            112.5, -112.5, 135.0, -135.0, 157.5, -157.5, 180.0,
        )
    ]

    scored = []
    max_pheromone = 0.0

    for ang in candidate_angles:
        rad = radians(ang)
        nx = pos[0] + eval_step * cos(rad)
        ny = pos[1] + eval_step * sin(rad)
        next_clearance = min(table.clearances((nx, ny)))

        moving_inward = next_clearance > current_clearance + 2.0
        if next_clearance <= inset and not moving_inward:
            continue

        edge = table.approaching_edge(pos, ang, inset_mm=inset)
        if edge.travel_mm < min_travel and not moving_inward:
            continue

        if blocking_pawn(pos, ang, pawns, pawn_lookahead) is not None:
            continue

        turn_plan = _plan_safe_turn(pos, current_heading_deg, ang, pawns)
        if turn_plan is False:
            continue

        if any(
            pawn_clearance((nx, ny), ang, pawn)
            <= PAWN_CLEARANCE_MM + extra_clearance
            for pawn in pawns
        ):
            continue

        cell = field.world_to_cell(nx, ny)
        blocked_penalty = 0.05 if field.is_blocked_cell(cell) else 1.0
        progress = (dist_now - dist((nx, ny), target)) / max(eval_step, 1.0)
        revisit_penalty = 0.30 if cell in recent_cells[-4:] else 1.0
        turn_penalty = abs(angle_difference(ang, current_heading_deg)) / 180.0
        inward_bonus = 1.5 if (current_clearance <= inset + 8.0 and moving_inward) else 1.0

        if direct_mode:
            score = (
                max(0.15, progress + 1.15) - 0.10 * turn_penalty
            ) * blocked_penalty * inward_bonus
        else:
            nx2 = pos[0] + field.cell_size_mm * 1.9 * cos(rad)
            ny2 = pos[1] + field.cell_size_mm * 1.9 * sin(rad)
            cell2 = field.world_to_cell(nx2, ny2)
            p1 = field.get_value(layer_name, cell)
            p2 = (
                0.0
                if field.is_blocked_cell(cell2)
                or min(table.clearances((nx2, ny2))) <= inset
                else field.get_value(layer_name, cell2)
            )
            pheromone = p1 + 0.55 * p2
            max_pheromone = max(max_pheromone, pheromone)

            score = (
                (1.0 + pheromone * 2.8) * max(0.15, progress + 1.15)
                - 0.15 * turn_penalty
            ) * revisit_penalty * blocked_penalty * inward_bonus
        scored.append((max(0.001, score), ang, turn_plan))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)

    if direct_mode or relaxed or max_pheromone >= 1.5:
        if direct_mode or relaxed or random.random() >= EXPLORATION_RATE:
            return scored[0][1], scored[0][2]
        top = scored[:3]
        picked = random.choices(top, weights=[item[0] for item in top], k=1)[0]
        return picked[1], picked[2]

    if random.random() < 0.85:
        return scored[0][1], scored[0][2]
    top = scored[: min(3, len(scored))]
    picked = random.choice(top)
    return picked[1], picked[2]


def _advance_step(
    robot,
    read,
    state,
    table,
    inset,
    step_limit_mm,
    *,
    get_pawns,
    vision_ready,
    on_vision_stop,
):
    start_pos = state.position
    start_clearance = min(table.clearances(start_pos))
    checkpoint = state.position
    next_check = 0.0
    moving = False
    moved_any = False

    while True:
        if not vision_ready():
            state = _wait_for_vision(
                robot, read, state, vision_ready, on_vision_stop
            )
            checkpoint = state.position
            moving = False

        if dist(state.position, start_pos) >= step_limit_mm:
            break

        cur_clearance = min(table.clearances(state.position))
        edge = table.approaching_edge(
            state.position, state.heading_deg, inset_mm=inset
        )
        if edge.travel_mm <= EDGE_STOP_MARGIN_MM and cur_clearance <= start_clearance + 1.0:
            break

        pawns = get_pawns()
        if (
            blocking_pawn(
                state.position,
                state.heading_deg,
                pawns,
                step_limit_mm + FRONT_MM,
            )
            is not None
            or _nearest_close_pawn(
                state.position, state.heading_deg, pawns, PAWN_CLEARANCE_MM + 4.0
            )
            is not None
        ):
            break

        now = monotonic()
        if not moving:
            robot.drive_wheels(FORWARD_SPEED_MMPS, FORWARD_SPEED_MMPS)
            next_check = now + PROGRESS_CHECK_SECONDS
            moving = True
            moved_any = True
        elif now >= next_check:
            if dist(state.position, checkpoint) < MIN_PROGRESS_MM:
                raise RuntimeError("前進中にCozmoの位置が変わりません。")
            checkpoint = state.position
            next_check = now + PROGRESS_CHECK_SECONDS

        state = read()

    robot.stop_all_motors()
    if moved_any:
        state = wait_for_braking(read)
    return state, dist(state.position, start_pos) >= 8.0


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0