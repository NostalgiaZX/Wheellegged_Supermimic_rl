#!/usr/bin/env python3
"""Inspect recorded wheel-leg poses with CPU forward kinematics in Viser."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
from threading import Event

import mujoco
import numpy as np
import viser
from mjviser import ViserMujocoScene

from lqr_rollout import ACTION_JOINT_NAMES, RECORD_DIR, XML


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=Path, help="Defaults to the newest parallel LQR clip")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()

    if args.motion_file is None:
        args.motion_file = max(RECORD_DIR.glob("*.npz"), key=lambda p: p.stat().st_mtime_ns, default=None)
        if args.motion_file is None:
            parser.error(f"No recordings in {RECORD_DIR}; provide --motion-file")
    with np.load(args.motion_file, allow_pickle=False) as motion:
        if "action_joint_names" not in motion or tuple(motion["action_joint_names"]) != ACTION_JOINT_NAMES:
            raise ValueError("Expected parallel f0/20/wheel action_joint_names")
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in motion["joint_names"]]
        joints = motion["joint_pos"]
        root_pos = motion["root_pos_w"]
        root_quat = motion["root_quat_w"]
        fps = float(motion["fps"].item())
    frames = len(joints)
    if (not frames or len(set(names)) != len(names) or joints.shape != (frames, len(names))
            or root_pos.shape != (frames, 3) or root_quat.shape != (frames, 4)
            or not np.isfinite(fps) or fps <= 0
            or not all(np.isfinite(x).all() for x in (joints, root_pos, root_quat))
            or not np.allclose(np.linalg.norm(root_quat, axis=1), 1.0, atol=1e-4)):
        raise ValueError("Invalid motion dimensions, FPS, or pose values")

    spec = mujoco.MjSpec.from_file(str(XML))
    spec.worldbody.add_geom(name="reference_ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=(1.2, 1.2, 0.01), rgba=(0.26, 0.30, 0.35, 1.0))
    model = spec.compile()
    data = mujoco.MjData(model)
    (free_joint,) = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    root_adr = model.jnt_qposadr[free_joint]
    addresses = []
    for name in names:
        joint = model.joint(name)
        if model.jnt_type[joint.id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Reference joint is not a hinge: {name}")
        addresses.append(model.jnt_qposadr[joint.id])

    def set_frame(index: int) -> None:
        data.qpos[root_adr:root_adr + 3] = root_pos[index]
        data.qpos[root_adr + 3:root_adr + 7] = root_quat[index]
        data.qpos[addresses] = joints[index]
        mujoco.mj_forward(model, data)

    set_frame(0)
    model.stat.center[:] = root_pos[0] - (0., 0., 0.045)
    server = viser.ViserServer(host=args.host, port=args.port, label="Wheel-leg reference")
    scene = ViserMujocoScene(server, model, num_envs=1)
    with server.gui.add_folder("Reference pose"):
        server.gui.add_html(
            f"<b>{escape(args.motion_file.name)}</b><br>{frames} frames @ {fps:g} Hz<br>"
            "Parallel LQR reference. No PD, policy, or physics stepping."
        )
        slider = server.gui.add_slider("Frame", min=0, max=max(1, frames - 1), step=1,
                                       initial_value=0, disabled=frames == 1)
        detail = server.gui.add_html("")

    def show(index: int) -> None:
        set_frame(index)
        scene.update_from_mjdata(data)
        rows = "".join(f"<tr><td>{escape(name)}</td><td>{q:+.4f}</td></tr>"
                       for name, q in zip(names, joints[index], strict=True))
        detail.content = (
            f"<b>Frame {index}</b> · t = {index / fps:.3f} s<br>"
            f"Root XYZ (m): {tuple(round(float(x), 5) for x in root_pos[index])}<br>"
            f"Root quaternion (wxyz): {tuple(round(float(x), 5) for x in root_quat[index])}<br>"
            f"<table><tr><th>Joint</th><th>rad</th></tr>{rows}</table>"
        )

    @slider.on_update
    def _(_event) -> None:
        show(int(slider.value))

    scene.create_scene_gui(camera_distance=1.2, camera_azimuth=135., camera_elevation=16.)
    show(0)
    print(f"[INFO] Reference ready: {frames} frames at {fps:g} Hz; frame 0 z={root_pos[0, 2]:.5f} m",
          flush=True)
    try:
        Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
