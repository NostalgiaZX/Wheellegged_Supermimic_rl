"""Check reset kinematics against independent MuJoCo site constraints (CPU)."""
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.parallel_kinematics import close_chain
from envs.robot_cfg import ACTION_JOINT_NAMES, ROBOT_XML


def main():
  model = mj.MjModel.from_xml_path(str(ROBOT_XML))
  data = mj.MjData(model)
  assert tuple(model.joint(i).name for i in model.actuator_trnid[:, 0]) == ACTION_JOINT_NAMES
  names = [model.joint(i).name for i in range(1, model.njnt)]
  motors = [names.index(n) for n in ACTION_JOINT_NAMES]
  torch.manual_seed(42)
  q = torch.tensor(model.qpos0[7:]).repeat(512, 1)
  q[:, motors] += torch.rand(512, 6) * .06 - .03
  dq = torch.randn_like(q)
  for dtype in (torch.float64, torch.float32):
    pos, vel = close_chain(q.to(dtype), dq.to(dtype), names)
    assert torch.equal(pos[:, motors], q.to(dtype)[:, motors])
    assert torch.equal(vel[:, motors], dq.to(dtype)[:, motors])
    errors = []
    for p, v in zip(pos, vel, strict=True):
      data.qpos[7:], data.qvel[6:] = p.numpy(), v.numpy()
      mj.mj_forward(model, data)
      eq = data.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
      assert eq.sum() == 12
      errors.append([np.linalg.norm(x[eq].reshape(4, 3), axis=1).max()
                     for x in (data.efc_pos, data.efc_vel)])
    print(dtype, 'max gap (m), relative speed (m/s):', np.max(errors, axis=0))
    assert np.max(errors) < (1e-12 if dtype == torch.float64 else 1e-6)


if __name__ == '__main__':
  main()
