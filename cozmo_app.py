"""実行モードと学習マップを選び、Cozmoに接続する。"""

from functools import partial

from algorithm.mapped_driving import (
    MIN_SENSOR_CLEARANCE_MM,
    TURN_MARGIN_MM,
)
from algorithm.mapping.corner_calibration import corner_start_pose
from algorithm.mapping.drive_map import DriveMap
from data.roaming_map_files import MAP_DIRECTORY, list_records


COZMO_SSID = "Cozmo_613F59"  # Cozmo本体のWi-Fi名に合わせる。


def main():
    try:
        while True:
            print(
                "\n1. マッピング"
                "\n2. 実走行試験"
                "\n3. フェロモン最短経路走行（角2辺タッチ位置補正・スタート/ゴール指定）"
                "\n0. 終了"
            )
            mode = _choose_number("番号を入力してください > ", 3)
            if mode == 0:
                return 0

            drive_map = None
            start_goal = None
            if mode == 1:
                print("長方形の机の中央付近で、Cozmoを最初に測る辺へほぼ直角に向けてください。")
                print("開始位置と向きに印を付け、段差を検知できる落下防止ガードを設置してください。")
            else:
                drive_map = _select_drive_map()
                if drive_map is None:
                    continue
                if mode == 2:
                    print("選んだマップを記録したときと同じ位置・向きにCozmoを置いてください。")
                else:
                    print(
                        "マッピングで最初に測った辺（正面）と左側の辺が交わる角から、"
                        "約15〜20cm内側にCozmoを置き、正面の辺へほぼ直角に向けてください。"
                    )
                    print("※起動直後に自動で正面・左の2辺へ触れて自己位置を補正します（角付近にポーンを置かないでください）。")
                    start_goal = _prompt_start_goal(drive_map)

            input("準備できたらEnterキーで接続します > ")
            from connect.network_check import run

            return run(
                COZMO_SSID,
                partial(
                    _start_mode,
                    mode=mode,
                    drive_map=drive_map,
                    start_goal=start_goal,
                ),
            )
    except (EOFError, KeyboardInterrupt):
        print("\nプログラムを終了します。")
        return 0
    except (OSError, ImportError) as error:
        print(f"起動できませんでした。{error}")
        return 1


def _prompt_start_goal(drive_map):
    """スタート・ゴール座標を入力で決める（空Enterなら角スタート／マップ左クリック指定）。"""
    inset = MIN_SENSOR_CLEARANCE_MM + drive_map.sensor_forward_mm + TURN_MARGIN_MM
    default_start, _, _, _, _ = corner_start_pose(
        drive_map.table, inset, drive_map.sensor_forward_mm
    )

    print(
        f"\nスタート地点の初期値（左前角の内側）: ({default_start[0]:.0f}, {default_start[1]:.0f}) mm"
    )
    start_mm = _input_point(
        "スタート座標を x,y (mm) で入力（Enterで角スタートのまま） > ",
        drive_map.table,
        inset,
        default=default_start,
    )
    goal_mm = _input_point(
        "ゴール座標を x,y (mm) で入力（Enterでマップ画面左クリック指定） > ",
        drive_map.table,
        inset,
        default=None,
    )
    return start_mm, goal_mm


def _input_point(prompt, table, inset, *, default):
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        parts = raw.replace(" ", "").split(",")
        if len(parts) != 2:
            print("形式は x,y （例: 200,-100）で入力してください。")
            continue
        try:
            point = (float(parts[0]), float(parts[1]))
        except ValueError:
            print("数値を入力してください。")
            continue
        if min(table.clearances(point)) <= inset:
            print("机の安全エリアの外側です。もう少し机の内側の座標を入力してください。")
            continue
        return point


def _select_drive_map():
    records = list_records(MAP_DIRECTORY)
    if not records:
        print("学習マップがありません。1. マッピングで記録してください。")
        return None

    while True:
        if len(records) == 1:
            record = records[0]
        else:
            print("\n使用する学習マップを選んでください。")
            for index, record in enumerate(records, start=1):
                print(f"{index}. {record.date_label}  {record.path.name}")
            print("0. モード選択に戻る")
            choice = _choose_number("マップの番号を入力してください > ", len(records))
            if choice == 0:
                return None
            record = records[choice - 1]

        try:
            drive_map = DriveMap(record.path)
        except (OSError, ValueError, OverflowError) as error:
            print(f"{record.path.name} は実走行に使えません。{error}")
            if len(records) == 1:
                return None
            continue

        print(f"使用するマップ {record.path.name}")
        return drive_map


def _choose_number(prompt, largest):
    while True:
        choice = input(prompt).strip()
        try:
            number = int(choice)
        except ValueError:
            number = -1
        if 0 <= number <= largest:
            return number
        print(f"0〜{largest}の番号を入力してください。")


def _start_mode(robot, *, mode, drive_map, start_goal):
    from algorithm.mapped_driving import drive_on_map
    from algorithm.mapping.table_measurement import MeasurementMap, measure_table
    from algorithm.virtual_pheromones.pheromone_field import PheromoneField
    from algorithm.virtual_pheromones.pheromone_navigation import (
        drive_with_pheromones,
    )
    from camera.camera_movie import show_camera
    from camera.pawn_detection import PawnCamera
    from telecommunication.config import TELECOM_CONFIG

    pawn_camera = None
    pheromone_field = None

    if mode == 1:
        map_data = MeasurementMap()
        drive = partial(measure_table, map_data=map_data)
    elif mode == 2:
        map_data = drive_map
        pawn_camera = PawnCamera()
        drive = partial(drive_on_map, drive_map=drive_map, pawn_camera=pawn_camera)
    else:
        map_data = drive_map
        pawn_camera = PawnCamera()
        inset = (
            MIN_SENSOR_CLEARANCE_MM
            + drive_map.sensor_forward_mm
            + TURN_MARGIN_MM
        )
        default_start, _, _, _, _ = corner_start_pose(
            drive_map.table, inset, drive_map.sensor_forward_mm
        )
        start_mm, goal_mm = start_goal or (default_start, None)
        pheromone_field = PheromoneField(
            table=drive_map.table,
            inset_mm=inset,
            cell_size_mm=TELECOM_CONFIG.pheromone_cell_mm,
            start_mm=start_mm,
            goal_mm=goal_mm,
            load_existing=TELECOM_CONFIG.load_saved_pheromone,
        )
        drive = partial(
            drive_with_pheromones,
            drive_map=drive_map,
            pheromone_field=pheromone_field,
            pawn_camera=pawn_camera,
        )

    show_camera(
        robot,
        drive=drive,
        show_map=True,
        telecom_config=TELECOM_CONFIG,
        map_data=map_data,
        camera_enabled=None,
        pawn_camera=pawn_camera,
        pheromone_field=pheromone_field,
    )