"""Virtual-work control of a parallel wheel-leg pair. No LQR or gain files."""
import mujoco as mj
import numpy as np
from pathlib import Path
from scipy.optimize import least_squares


XML = Path(__file__).resolve().parents[1] / 'resources/robots/infantry_V2/infantry_V2.xml'


def assemble(height, dt):
    """Move the XML reset assembly continuously to upright with both loops closed."""
    spec = mj.MjSpec.from_file(str(XML))
    spec.worldbody.add_geom(name='floor', type=mj.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, .05], contype=2, conaffinity=1)
    m = spec.compile()
    m.opt.timestep = dt
    d = mj.MjData(m)
    d.qpos[2] = height
    pairs = np.array([[m.site(f'{side}_{branch}_site{i}').id for branch in ('front','rear')]
                      for side in ('Left','Right') for i in (1,2)])
    ctrl = VirtualLeg(m, d, pairs)
    ids = m.dof_jntid[ctrl.joints.ravel()]
    addr = m.jnt_qposadr[ids]
    mj.mj_forward(m, d)
    start = d.xpos[ctrl.axles][:, [0,2]].copy()

    def residual(q, goal):
        d.qpos[addr] = q
        mj.mj_forward(m, d)
        gap = d.site_xpos[pairs[:,0]] - d.site_xpos[pairs[:,1]]
        return np.r_[gap.ravel(), (d.xpos[ctrl.axles][:, [0,2]] - goal).ravel()]

    for goal in np.linspace(start, np.tile([0., ctrl.radius], (2, 1)), 11)[1:]:
        sol = least_squares(residual, d.qpos[addr], args=(goal,), gtol=1e-11)
        if abs(residual(sol.x, goal)).max() > 1e-6:
            raise ValueError('Cannot assemble XML at requested height')
    return ctrl


class VirtualLeg:
    def __init__(self, m, d, pairs):
        self.m, self.d, self.pairs = m, d, pairs
        self.base = m.body('base_Link_del').id
        self.axles = [m.body(s+'_wheel_Link').id for s in 'lr']
        self.hips = [m.body(s+'f0_Link').id for s in 'lr']
        self.hinge = np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_HINGE)
        self.names = [m.joint(i).name for i in self.hinge]
        self.joints = np.array([[m.joint(s+suffix).dofadr[0] for suffix in (
            'f0_Joint','20_Joint','f1_Joint','21_Joint' if s=='l' else '21_Link',
            '22_Joint','23_Joint')] for s in 'lr'])
        self.jac = np.empty((2, 3, m.nv))
        self.support = -m.body_mass.sum()*m.opt.gravity[2]/2
        self.hip_z = m.body_pos[self.hips, 2].mean()
        self.radius = np.mean([max(m.geom(s+'_wheel_Link_geom').size) for s in 'lr'])
        self.floor = m.geom('floor').id
        self.wheels = [m.geom(s+'_wheel_Link_geom').id for s in 'lr']
        self.motor_names = [m.joint(i).name for i in m.actuator_trnid[:,0]]
        order = [s+suffix for s in 'lr' for suffix in ('f0_Joint','20_Joint','_wheel_Joint')]
        self.order = [order.index(name) for name in self.motor_names]

    def kinematics(self, R):
        m, d = self.m, self.d
        # Sagittal world axes, horizontal aligned with the heading.
        x, y = R[:2, 0] / np.linalg.norm(R[:2, 0])
        plane = np.array([[x, y, 0.], [0., 0., -1.]])
        r = (d.xpos[self.axles]-d.xpos[self.hips]) @ plane.T
        length = np.linalg.norm(r, axis=1)
        angle = np.arctan2(r[:, 0], r[:, 1])
        # Differentiate (length, leg angle) w.r.t. relative wheel position.
        polar = np.stack((r/length[:, None], r[:, ::-1]*[1,-1]/length[:, None]**2), axis=1)
        A, B = self.jac
        J = np.empty((2, 2, m.nv))
        for i in range(2):
            mj.mj_jacBody(m, d, A, None, self.axles[i])
            mj.mj_jacBody(m, d, B, None, self.hips[i])
            J[i] = polar[i] @ plane @ (A-B)
        rates = J @ d.qvel
        # Eliminate the four passive rates on each side using both loop constraints.
        C = np.empty((2, 4, 6))
        for i, (a, b) in enumerate(self.pairs):
            mj.mj_jacSite(m, d, A, None, a)
            mj.mj_jacSite(m, d, B, None, b)
            side, loop = divmod(i, 2)
            C[side, 2*loop:2*loop+2] = R.T[[0, 2]] @ (A-B)[:, self.joints[side]]
        try:
            passive = np.linalg.solve(C[:, :, 2:], -C[:, :, :2])
        except np.linalg.LinAlgError as exc:
            raise StopIteration('singular linkage') from exc
        reduced = np.take_along_axis(J, self.joints[:, None, :], axis=2)
        return length, angle, rates, reduced[:, :, :2] + reduced[:, :, 2:] @ passive

    def step(self, height, extra=0., hip_ff=0., wheel_ff=0.):
        m, d = self.m, self.d
        mj.mj_forward(m, d)
        R = d.xmat[self.base].reshape(3, 3)
        if not np.isfinite(d.qpos).all() or R[2, 2] < .8:
            raise StopIteration('fell')
        pitch = np.arcsin(-R[2, 0])
        roll = np.arctan2(R[2, 1], R[2, 2])
        wx, wy, wz = d.qvel[3:6]
        L, angle, rates, J = self.kinematics(R)
        contacts = set()
        for c in d.contact:
            contacts.update((c.geom1, c.geom2))
        grounded = np.array([g in contacts for g in self.wheels])
        # Impedance and mechanical virtual work. Feedback coefficients are
        # controller tuning, not robot mass, inertia or actuator specifications.
        target = (height + self.hip_z*R[2, 2] - self.radius)/np.cos(angle).mean()
        force = self.support + 2300*(target-L.mean()) - 90*rates[:, 0] + extra
        force += np.array([-1,1]) * (180*roll + 18*wx)
        hip = -40*pitch - 6*wy + hip_ff - 90*(angle-angle.mean()) - 3*(rates[:,1]-rates[:,1].mean())
        lean = (d.subtree_com[self.base, 0] - d.xpos[self.axles, 0].mean()) / L.mean()
        wheel = (22*lean - 2*rates[:,1].mean() + 4*d.qvel[0]
                 + 6*d.qpos[0] + wheel_ff + np.array([1,-1])*.6*wz)
        # Wheel motor reacts on the carrier: compensate its virtual torque.
        wheel = wheel if grounded.any() else np.zeros(2)
        wrench = np.stack([force, hip-wheel], axis=1)
        tau = np.empty((2,3))
        tau[:, :2] = np.einsum('ijk,ij->ik', J, wrench)
        tau[:, 2] = wheel * [1,-1]
        requested = tau.ravel()[self.order]
        d.ctrl[:] = np.clip(requested, *m.actuator_ctrlrange.T)
        mj.mj_fwdActuation(m, d)
        gap = d.site_xpos[self.pairs[:,0]] - d.site_xpos[self.pairs[:,1]]
        row = dict(wheel_contacts=grounded, other_contact=bool(contacts-{self.floor,*self.wheels}),
                   command=[height,0.,0.], torque_requested=requested, torque=d.actuator_force.copy(),
                   closure=np.linalg.norm(gap, axis=1).max(), leg_length=L,
                   root_pos_w=d.qpos[:3].copy(), root_quat_w=d.qpos[3:7].copy(),
                   root_lin_vel_w=d.qvel[:3].copy(), root_ang_vel_w=R @ d.qvel[3:6],
                   joint_pos=d.qpos[m.jnt_qposadr[self.hinge]].copy(),
                   joint_vel=d.qvel[m.jnt_dofadr[self.hinge]].copy())
        mj.mj_step(m, d)
        return row
