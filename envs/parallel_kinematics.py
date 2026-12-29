"""Batched reset projection for the two planar loops of infantry_V2."""
import torch


def _cross(a, b):
  return (a.conj() * b).imag


def _intersect(p, q, dp, dq, u0, v0, seed):
  """Solve p + u = q + v in the leg plane; seed selects the assembly branch."""
  delta = q - p
  distance = delta.abs()
  along = (distance.square() + abs(u0)**2 - abs(v0)**2) / (2 * distance)
  height = (abs(u0)**2 - along.square()).sqrt()
  side = torch.where(_cross(delta, seed) >= 0, 1., -1.)
  u = delta / distance * (along + 1j * side * height)
  v = u - delta
  # Differentiate the closure: u * omega_u - v * omega_v = (dq - dp) / i.
  rhs = -1j * (dq - dp)
  det = _cross(u, v)
  return u / u0, v / v0, _cross(rhs, v) / det, _cross(rhs, u) / det


def close_chain(q, dq, names):
  """Return full states with unchanged motors, wheels and rollers. Last axis = names."""
  out, vel = q.clone(), dq.clone()
  for side, sign in [('l', 1), ('r', -1)]:
    labels = ['f0_Joint', '20_Joint', 'f1_Joint',
              '21_Link' if side == 'r' else '21_Joint', '22_Joint', '23_Joint']
    ids = [names.index(side + label) for label in labels]
    # Mirror right to left. Complex numbers encode local (x,y) in the MJCF
    # hinge plane; lengths are body offsets and connect sites in metres.
    angles = sign * q[..., ids].double()
    f, b, knee, t, _, _ = angles.unbind(-1)
    wf, wb = (sign * dq[..., ids[:2]].double()).unbind(-1)
    front, back = torch.exp(1j * f), torch.exp(1j * b)
    p, a = back * (-.016285 + .092933j), front * .09435
    u, v = .11063 + .019387j, .11232j
    r21, r22, w21, w22 = _intersect(
        p, a, 1j * wb * p, 1j * wf * a, u, v, u * torch.exp(1j * (b + t)))
    axle = front * .17472
    link = r22 * (-.018032 - .17268j)
    pivot = p + r21 * u + link
    dpivot = 1j * (wb * p + w21 * r21 * u + w22 * link)
    finger = -.0160931 - .0609099j
    rk, r23, wk, w23 = _intersect(
        axle, pivot, 1j * wf * axle, dpivot, finger, .08037,
        finger * torch.exp(1j * (f + knee)))
    relative = torch.stack((rk / front, r21 / back, r22 / r21, r23 / r22), -1)
    old = angles[..., 2:]
    solved = old + torch.angle(relative * torch.exp(-1j * old))
    rates = torch.stack((wk - wf, w21 - wb, w22 - w21, w23 - w22), -1)
    out[..., ids[2:]] = (sign * solved).to(q.dtype)
    vel[..., ids[2:]] = (sign * rates).to(dq.dtype)
  if not (torch.isfinite(out).all() & torch.isfinite(vel).all()):
    raise ValueError('Unreachable or singular parallel leg reset; check motor angles')
  return out, vel
