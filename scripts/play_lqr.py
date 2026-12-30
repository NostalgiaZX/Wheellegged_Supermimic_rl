#!/usr/bin/env python3
"""Play the CPU MuJoCo LQR controller interactively (no checkpoint or GPU)."""

import argparse
from html import escape
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco as mj
import numpy as np
import viser
from mjviser import ViserMujocoScene

from lqr_rollout import DEFAULT_GAIN, RECORD_DIR, ROOT, Teacher, gains, setup
from lqr_clips import FPS, Replay, save_clip
from lqr_startup import Phase, ProneStartup, reset_startup_pose
from wheelleg_teleop import TeleopState, install_teleop_routes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8082)
    p.add_argument("--height", type=float, default=0.18)
    p.add_argument("--lin-vel", type=float, default=2.0, help="W/S speed (m/s)")
    p.add_argument("--yaw-vel", type=float, default=1.0, help="A/D yaw rate (rad/s)")
    p.add_argument("--height-rate", type=float, default=0.10, help="J/K rate (m/s)")
    p.add_argument("--gain", type=Path, default=DEFAULT_GAIN)
    p.add_argument("--record-dir", type=Path, default=RECORD_DIR)
    p.add_argument(
        "--startup-seed", type=int, help="Reproduce the sequence of random reset poses"
    )
    a = p.parse_args()
    rates = [a.lin_vel, a.yaw_vel, a.height_rate]
    if not 0.10 <= a.height <= 0.25 or not np.isfinite(rates).all() or min(rates) < 0:
        p.error("height must be 0.10–0.25 m and rates finite and nonnegative")
    dt = 0.005
    replay_only = a.gain == DEFAULT_GAIN and not a.gain.is_file()
    K = None if replay_only else gains(a.gain)
    m, d, qa, da, pairs = setup(a.height, dt, prone=True)
    folded_pose = d.qpos.copy()
    rng = np.random.default_rng(a.startup_seed)
    angles = reset_startup_pose(m, d, qa, folded_pose, rng)

    def controller():
        return Teacher(m, d, qa, da, pairs, K)

    teacher = controller()
    startup = ProneStartup(teacher, a.height)
    keys = TeleopState(a.height, *rates)
    install_teleop_routes(keys)
    m.stat.center[:] = [0, 0, a.height]
    server = viser.ViserServer(host=a.host, port=a.port, label="Wheel-leg LQR · live")
    scene = ViserMujocoScene(server, m, num_envs=1)
    scene.create_scene_gui(
        camera_distance=1.3, camera_azimuth=135.0, camera_elevation=18.0
    )
    server.scene.add_grid(
        "/ground_grid",
        width=20,
        height=20,
        cell_size=0.25,
        section_size=1,
        position=(0.0, 0.0, 0.002),
    )
    server.gui.add_html(
        '<iframe title="W/S A/D J/K keyboard" src="/teleop" style="width:100%;height:120px;border:0"></iframe>'
    )
    actions = SimpleQueue()
    button = server.gui.add_button("Reset · 随机复位并暂停")
    start = server.gui.add_button("Start startup · 开始起身")
    button.on_click(lambda _: actions.put(("reset", None)))
    start.on_click(lambda _: actions.put(("start", None)))
    info = server.gui.add_html("已暂停，等待开始起身。")
    with server.gui.add_folder("Dataset · 录制 / 回放"):
        record = server.gui.add_button("开始 / 停止录制并保存")
        path_box = server.gui.add_text(
            "回放文件（项目相对路径或录制文件名）", initial_value=""
        )
        play = server.gui.add_button("回放指定文件")
        live = server.gui.add_button("结束回放，返回驾驶")
        notice = server.gui.add_html("可先开启录制，再点击开始起身。")
    record.on_click(lambda _: actions.put(("record", None)))
    if replay_only:
        button.disabled = start.disabled = record.disabled = True
        live.label = "结束回放"
        notice.content = "仅回放模式：未加载驾驶增益。请输入项目内的 NPZ 路径。"
    play.on_click(lambda _: actions.put(("play", path_box.value.strip())))
    live.on_click(lambda _: actions.put(("live", None)))
    rows = None
    replay = None
    clip_tick = 0
    replay_tick = 0
    height = a.height
    waiting = True

    def finish(reason):
        nonlocal rows
        if not rows:
            rows = None
            notice.content = "没有采样帧，未创建文件。"
            return
        path = save_clip(a.record_dir, rows, teacher.names, reason)
        path_box.value = path.name
        notice.content = (
            f"已保存 {len(rows)} 帧（{len(rows) / FPS:.2f} s）：{escape(path.name)}"
        )
        print(f"[dataset] {path} · {len(rows)} frames · {reason}", flush=True)
        rows = None

    server.on_client_disconnect(lambda _: keys.set_keys([]))
    scene.update_from_mjdata(d)
    failed = False
    n = 0
    deadline = time.monotonic()
    try:
        while True:
            try:
                while True:
                    action, value = actions.get_nowait()
                    if replay_only and action not in ("play", "live"):
                        continue
                    if action == "reset":
                        if rows is not None or replay is not None:
                            notice.content = "请先停止并保存录制，或结束回放，再复位。"
                            continue
                        angles = reset_startup_pose(m, d, qa, folded_pose, rng)
                        teacher = controller()
                        startup = ProneStartup(teacher, a.height)
                        keys.reset(a.height)
                        failed = False
                        waiting = True
                        n = 0
                        notice.content = "已复位并暂停；可先开启录制，再点击开始起身。"
                    elif action == "start" and replay is None and waiting:
                        waiting = False
                        keys.reset(a.height)
                        n = 0
                        notice.content = (
                            "已开始起身。" if rows is None else "● 正在录制起身。"
                        )
                    elif action == "record":
                        if rows is not None:
                            finish("button")
                        elif replay is not None or failed:
                            notice.content = "请先返回驾驶模式或复位车体，再开始录制。"
                        else:
                            rows = []
                            clip_tick = 0
                            notice.content = (
                                "● 录制已就绪；点击开始起身后从第一帧记录。"
                                if waiting
                                else "● 正在录制；再次点击录制按钮保存。"
                            )
                    elif action == "play":
                        if rows is not None:
                            notice.content = "正在录制，请先停止并保存。"
                            continue
                        if not value:
                            notice.content = "请填写 NPZ 文件名或项目相对路径。"
                            continue
                        path = Path(value)
                        if not path.is_absolute():
                            path = (
                                a.record_dir if len(path.parts) == 1 else ROOT
                            ) / path
                        path = path.resolve()
                        if path.suffix != ".npz" or not any(
                            path.is_relative_to(r.resolve())
                            for r in (ROOT, a.record_dir)
                        ):
                            raise ValueError("请选择项目或录制目录内的 NPZ 文件。")
                        replay = Replay(path, m, teacher.names)
                        replay_tick = 0
                        keys.set_keys([])
                        notice.content = f"回放：{escape(path.name)}（驾驶输入已暂停）"
                    elif action == "live" and replay is not None:
                        replay = None
                        keys.reset(height)
                        notice.content = "已结束回放。" if replay_only else "已返回录制回放前的驾驶现场。"
            except Empty:
                pass
            except Exception as exc:
                notice.content = f"操作失败：{escape(str(exc))}"
            if not server.get_clients():
                time.sleep(0.05)
                deadline = time.monotonic()
                continue
            if replay is not None:
                last = replay.frames - 1
                index = min(int(replay_tick * dt * replay.fps), last)
                if (
                    replay_tick % 8 == 0
                    or index == last
                    and replay_tick == int(last / (dt * replay.fps))
                ):
                    scene.update_from_mjdata(replay.show(index))
                    info.content = f"<b>回放 · {'已结束' if index == last else '播放中'}</b> · {index + 1}/{replay.frames} 帧 · {index / replay.fps:.2f} s"
                replay_tick += 1
                deadline = max(deadline + dt, time.monotonic() - dt)
                time.sleep(max(0.0, deadline - time.monotonic()))
                continue
            previous_phase = startup.phase
            row = None
            record_frame = rows is not None and clip_tick % round(1 / (FPS * dt)) == 0
            sample_phase = previous_phase
            advanced_from = d.time
            if waiting:
                vx, wz, height = 0.0, 0.0, startup.height
            elif previous_phase != Phase.READY:
                vx, wz = 0.0, 0.0
                row = startup.step(record_frame)
                height = startup.height
                failed = startup.phase == Phase.FAILED
                if startup.phase == Phase.BALANCE:
                    sample_phase = Phase.BALANCE
                if startup.phase == Phase.READY:
                    keys.reset(a.height)
                    notice.content = (
                        "Startup 完成；LQR 已接管。"
                        if rows is None
                        else "Startup 完成；录制继续。"
                    )
                if failed and previous_phase != Phase.FAILED and rows is not None:
                    notice.content = "起身失败，录制已暂停；可保存已录轨迹。"
            else:
                vx, wz, height = keys.update(dt if not failed else 0.0)
            if not waiting and not failed and previous_phase == Phase.READY:
                try:
                    row = teacher.step(
                        height,
                        vx,
                        wz,
                        record_frame,
                    )
                except StopIteration:
                    failed = True
                    if rows is not None:
                        notice.content = (
                            "车体已倾倒，录制暂停。点击录制按钮保存已有轨迹。"
                        )
            if rows is not None and d.time > advanced_from:
                clip_tick += 1
                if row is not None:
                    row["phase"] = sample_phase.name
                    rows.append(row)
            if n % 8 == 0:
                mj.mj_forward(m, d)
                scene.update_from_mjdata(d)
            if n % 40 == 0 or previous_phase != startup.phase:
                R = d.xmat[teacher.bid].reshape(3, 3)
                measured = (R.T @ d.qvel[:3])[0]
                status = {
                    Phase.ROTATE: "Startup · 双腿向中心旋转",
                    Phase.ADJUST_LEG_ANGLE: "Startup · 收腿并对中",
                    Phase.BALANCE: "Startup · LQR 接管，平滑升高",
                    Phase.READY: "LIVE · CPU MuJoCo",
                    Phase.FAILED: f"Startup failed · {escape(startup.failure)}",
                }[startup.phase]
                if failed and startup.phase == Phase.READY:
                    status = "FALLEN — reset to continue"
                if waiting:
                    status = "仅回放 · 等待选择 NPZ" if replay_only else "已暂停 · 等待开始起身"
                info.content = (
                    f"<b>{status}</b> · t={d.time:.1f}s<br>"
                    f"Command: vx={vx:+.2f} m/s, wz={wz:+.2f} rad/s, height={height:.3f} m<br>"
                    f"Measured: vx={measured:+.2f} m/s, wz={d.qvel[5]:+.2f} rad/s, height={d.qpos[2]:.3f} m"
                )
                if startup.phase != Phase.READY:
                    info.content += (
                        f"<br>Initial legs L/R: {angles[0]:+.2f} / {angles[1]:+.2f} rad"
                    )
                if rows is not None:
                    info.content += (
                        f"<br>● 录制：{len(rows)} 帧 · {len(rows) / FPS:.2f} s"
                    )
            n += 1
            deadline = max(deadline + dt, time.monotonic() - dt)
            time.sleep(max(0.0, deadline - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
