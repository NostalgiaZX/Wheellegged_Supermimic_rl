"""Manual LQR episodes: numeric motion and synchronized controls in one NPZ."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4
import numpy as np
import mujoco as mj
from lqr_rollout import ACTION_JOINT_NAMES, GUIDE_JOINTS

FPS = 100


def save_clip(folder, rows, names, reason):
    if not rows:
        raise ValueError("No samples recorded")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"lqr_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:10]}.npz"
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
        self.addresses = [model.joint(n).qposadr[0] for n in labels]

    def show(self, frame):
        self.data.qpos[:3] = self.pos[frame]
        self.data.qpos[3:7] = self.quat[frame]
        self.data.qpos[self.addresses] = self.joints[frame]
        mj.mj_forward(self.model, self.data)
        return self.data
