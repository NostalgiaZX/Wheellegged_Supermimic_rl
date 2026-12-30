"""State-only PPO recordings and isolated pose playback."""

from datetime import datetime
from html import escape
from pathlib import Path
from uuid import uuid4
import numpy as np
import mujoco as mj
ROOT = Path(__file__).resolve().parents[1]
RECORD_DIR = ROOT / 'motion_recordings'
XML = ROOT / 'resources/robots/infantry_V2/infantry_V2.xml'
ACTION_JOINT_NAMES = tuple(s + j for s in 'lr' for j in ('f0_Joint','20_Joint','_wheel_Joint'))
GUIDE_JOINTS = {f'usher{i}_Joint' for i in range(1,5)}

FPS = 100


def save_clip(folder, rows, names, reason):
    if not rows:
        raise ValueError("No samples recorded")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"motion_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:10]}.npz"
    arrays = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    start = arrays["time"][0]
    arrays["time"] = arrays["time"] - start
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            fps=FPS,
            joint_names=names,
            action_joint_names=ACTION_JOINT_NAMES,
            command_names=["height", "vx", "wz"],
            sim_start_time=start,
            stop_reason=reason,
            **arrays,
        )
    return path


class Replay:
    """Render recorded poses in separate MjData; never advance or modify the live plant."""

    def __init__(self, path, model, names):
        with np.load(path, allow_pickle=False) as clip:
            if "action_joint_names" not in clip or tuple(clip["action_joint_names"]) != ACTION_JOINT_NAMES:
                raise ValueError("Expected parallel f0/20/wheel action_joint_names")
            self.fps = float(clip["fps"].item())
            labels = [
                n.decode() if isinstance(n, bytes) else str(n)
                for n in clip["joint_names"]
            ]
            if (
                len(set(labels)) != len(labels)
                or set(labels) - set(names)
                or set(names) - set(labels) - GUIDE_JOINTS
            ):
                raise ValueError("Joint list does not match the loaded robot")
            self.joints = np.asarray(clip["joint_pos"], dtype=float)
            self.pos = np.asarray(clip["root_pos_w"], dtype=float)
            self.quat = np.asarray(clip["root_quat_w"], dtype=float)
        self.frames = len(self.pos)
        if not (
            0 < self.fps <= 1000
            and self.frames
            and self.joints.shape == (self.frames, len(labels))
            and self.pos.shape == (self.frames, 3)
            and self.quat.shape == (self.frames, 4)
            and all(np.isfinite(a).all() for a in (self.pos, self.quat, self.joints))
            and np.allclose(np.linalg.norm(self.quat, axis=1), 1, atol=1e-4)
        ):
            raise ValueError("Invalid motion dimensions, FPS or pose values")
        self.model = model
        self.data = mj.MjData(model)
        addr = {model.joint(i).name.split('/')[-1]: model.jnt_qposadr[i]
                for i in range(model.njnt) if model.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE}
        self.addresses = [addr[n] for n in labels]
        free, = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)
        self.root = model.jnt_qposadr[free]

    def show(self, frame):
        self.data.qpos[self.root:self.root+3] = self.pos[frame]
        self.data.qpos[self.root+3:self.root+7] = self.quat[frame]
        self.data.qpos[self.addresses] = self.joints[frame]
        mj.mj_forward(self.model, self.data)
        return self.data


class MotionPanel:
    """Callbacks enqueue requests; only the viewer thread touches the environment."""

    def __init__(self, viewer, command):
        self.viewer, self.command = viewer, command
        self.env = viewer.env.unwrapped
        self.names = tuple(command.robot.joint_names)
        self.rows = self.replay = None
        self.index = 0
        gui = viewer._server.gui
        with gui.add_folder('Motion · 录制 / 回放'):
            self.path = gui.add_text('录制文件名或项目相对路径', initial_value='')
            for label, op in [('开始 / 停止录制并保存', 'record'), ('从头回放', 'play'), ('返回驾驶', 'live')]:
                gui.add_button(label).on_click(
                    lambda _, op=op: viewer.request_action('CUSTOM', ('motion', op, self.path.value.strip())))
            self.info = gui.add_html('录制当前环境。回放可使用主面板暂停、单步和调速。')

    def handle(self, op, value):
        try:
            if op == 'record':
                if self.replay is not None:
                    raise ValueError('请先返回驾驶。')
                if self.rows is not None:
                    self.finish('button')
                else:
                    if not np.isclose(self.env.step_dt * FPS, 1.):
                        raise ValueError('录制需要 100 Hz 控制频率。')
                    self.env_idx = self.viewer._scene.env_idx
                    self.rows = []
                    self.info.content = f'● 录制环境 {self.env_idx}，再次点击保存。'
            elif op == 'play':
                if self.rows is not None:
                    raise ValueError('请先停止录制并保存。')
                path = Path(value)
                path = ((RECORD_DIR if len(path.parts) == 1 else ROOT) / path).resolve()
                if path.suffix != '.npz' or not path.is_relative_to(ROOT):
                    raise ValueError('请选择项目内的 NPZ 文件。')
                clip = Replay(path, self.env.sim.mj_model, self.names)
                if self.replay is None:
                    self.was_paused = self.viewer._is_paused
                self.replay, self.index = clip, 0
                self.command.teleop.set_keys([])
                self.viewer.resume()
                self.info.content = '回放：' + escape(str(path.relative_to(ROOT)))
            elif op == 'live' and self.replay is not None:
                self.replay = None
                self.command.teleop.set_keys([])
                if self.was_paused:
                    self.viewer.pause()
                else:
                    self.viewer.resume()
                self.info.content = '已返回驾驶。'
        except Exception as exc:
            self.info.content = '操作失败：' + escape(str(exc))

    def capture(self):
        if self.rows is None:
            return
        i = self.env_idx
        d = self.command.robot.data
        fields = dict(root_pos_w=d.root_link_pos_w[i]-self.env.scene.env_origins[i],
                      root_quat_w=d.root_link_quat_w[i], root_lin_vel_w=d.root_link_lin_vel_w[i],
                      root_ang_vel_w=d.root_link_ang_vel_w[i], joint_pos=d.joint_pos[i],
                      joint_vel=d.joint_vel[i], command=self.command.command[i, [2, 0, 1]])
        self.rows.append(dict(time=len(self.rows)/FPS,
                              **{k: v.detach().cpu().numpy().copy() for k, v in fields.items()}))
        if len(self.rows) % 25 == 0:
            self.info.content = f'● 环境 {i} · {len(self.rows)} 帧 · {len(self.rows)/FPS:.2f} s'

    def finish(self, reason):
        if self.rows is None:
            return
        if len(self.rows) >= 2:
            path = save_clip(RECORD_DIR, self.rows, self.names, reason)
            self.path.value = path.name
            self.info.content = f'已保存 {len(self.rows)} 帧：{escape(path.name)}'
        else:
            self.info.content = '不足两帧，未生成文件。'
        self.rows = None

    def advance(self):
        self.index = min(self.index + self.env.step_dt*self.replay.fps, self.replay.frames-1)
        if self.index >= self.replay.frames-1:
            self.viewer.pause()
            return False
        return True

    def render(self):
        frame = int(self.index)
        with self.viewer._sim_lock:
            self.viewer._scene.update_from_mjdata(self.replay.show(frame))
        self.viewer._body_state_html.content = (
            f'轨迹回放 · {frame+1}/{self.replay.frames} 帧 · {frame/self.replay.fps:.2f} s')
