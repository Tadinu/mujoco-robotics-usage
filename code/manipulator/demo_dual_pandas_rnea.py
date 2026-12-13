"""
Ref for RNEA:
https://www.youtube.com/watch?v=nPJPJQMMfPw
https://www.youtube.com/watch?v=-CTzSjwghYI
https://royfeatherstone.org/papers/icra00.pdf
https://hades.mech.northwestern.edu/images/7/7f/MR.pdf
https://modernrobotics.northwestern.edu/nu-gm-book-resource/8-3-newton-euler-inverse-dynamics
https://github.com/Agaggar/PyTorch_MR/blob/master/packages/PyTorch/src/pytorch_mr/core.py

https://scaron.info/robotics/recursive-newton-euler-algorithm.html
https://grasp.study/courses/bc91cf46-00c8-4971-910a-b8de75d85cff/modules/20362e79-16ba-47fa-b4cc-a3a20a026ac4/lessons/0b98e58e-c9f3-4e6c-a30f-568e07d5352a

To each link
* F=ma for linear motion
* n=Iω˙+ω×Iω for rotational motion

* Forward recursion: link i's moving also causes link i+1 to move, which also cause link i+2 to move and so on.
motion of link i = (transformed motion of parent i−1) + (motion induced by joint i)
-> Calculate joints' vel, acc

* Backward recursion: The force exerted on link i depends on the forces needed to move all subsequent links (i+1, i+2, etc.)
force from parent i−1 = (inertial force of link i ) +(∑forces transmitted to children of i)
-> Calculate joints' forces/torques

Dual Franka Panda simulation in ONE MuJoCo model and ONE viewer.

Robot 1 (master, has actuators):
    - Mink Cartesian figure-eight trajectory
    - Joint-space PD + MuJoCo bias compensation, converted to the Panda's
      position-servo actuator `ctrl` by inverting the actuator's affine law

Robot 2 (follower, NO actuators):
    - Tracks Robot 1's q / qvel / qacc with a COMPUTED-TORQUE controller
          qacc_cmd = qacc_m + Kp (q_m - q_f) + Kd (qvel_m - qvel_f)
          tau      = RNEA(q_f, qvel_f, qacc_cmd)            (custom Torch RNEA)
    - Writes the generalized force straight into data.qfrc_applied.
      (This is the correct slot: MuJoCo dynamics are
          M qacc + qfrc_bias = qfrc_applied + qfrc_passive + qfrc_actuator + qfrc_constraint
       and the follower has qfrc_actuator = 0.)

Assumptions:
    - Fixed-base arm, scalar hinge joints, at most one joint per body
    - No contact / joint-limit forces on the follower arm
    - Gripper fingers of the follower are held by a small PD (they are not in the RNEA)

Usage:
    python demo_dual_pandas_rnea.py                      # viewer
    python demo_dual_pandas_rnea.py --headless --duration 10
    python demo_dual_pandas_rnea.py --xml /path/to/panda.xml
"""

import argparse
import re
import tempfile
import time
from pathlib import Path

import mink
import mujoco as mj
import numpy as np
import torch

# ============================================================
# Configuration
# ============================================================

PANDA_XML = (Path(__file__).parent.parent.parent / "asset" / "panda" / "panda.xml").resolve()

DT = 0.002

MASTER_PREFIX = "master_"
FOLLOWER_PREFIX = "follower_"

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
FINGER_NAMES = ["finger_joint1", "finger_joint2"]
GRIPPER_ACT = "actuator8"

EE_SITE = "ee"

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
GRIPPER_OPEN_CTRL = 255.0  # tendon actuator ctrl range is 0..255
FINGER_OPEN_Q = 0.04

# Robot placement in the shared world.
MASTER_POS = np.array([0.0, -0.55, 0.0])
FOLLOWER_POS = np.array([0.0, 0.55, 0.0])

# Figure-eight trajectory.
TRAJ_A = 0.12
TRAJ_B = 0.08
TRAJ_FREQ = 0.25

# Master joint-space controller.
KP = 180.0
KD = 25.0

# Follower computed-torque feedback (critically damped: KD = 2 sqrt(KP)).
FOLLOWER_KP = 2500.0
FOLLOWER_KD = 100.0

# Follower finger hold.
FINGER_KP = 200.0
FINGER_KD = 10.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.float64


# ============================================================
# Utility functions
# ============================================================

def get_id(model, obj_type, name):
    idx = mj.mj_name2id(model, obj_type, name)
    if idx < 0:
        raise ValueError(f"MuJoCo object not found: {name}")
    return idx


def get_joint_ids(model, prefix, names):
    return [get_id(model, mj.mjtObj.mjOBJ_JOINT, prefix + n) for n in names]


def get_qpos_dof_ids(model, joint_ids):
    qpos_ids = np.array([model.jnt_qposadr[j] for j in joint_ids], dtype=int)
    dof_ids = np.array([model.jnt_dofadr[j] for j in joint_ids], dtype=int)
    return qpos_ids, dof_ids


def torch_vec(x):
    return torch.as_tensor(np.asarray(x).copy(), dtype=TORCH_DTYPE, device=DEVICE)


def cross(a, b):
    return torch.linalg.cross(a, b)


# ============================================================
# Build one combined MuJoCo model
# ============================================================

def make_passive_xml(source_xml):
    """Temporary copy of the Panda XML without its <actuator> section
    (placed beside the original so relative mesh paths stay valid)."""
    xml_text = source_xml.read_text()
    xml_text, count = re.subn(r"<actuator\b[^>]*>.*?</actuator\s*>", "",
                              xml_text, flags=re.DOTALL)
    if count == 0:
        raise RuntimeError("Could not find an <actuator> section in the Panda XML.")

    temp = tempfile.NamedTemporaryFile(mode="w", suffix="_passive.xml", prefix="panda_",
                                       dir=source_xml.parent, delete=False)
    temp.write(xml_text)
    temp.close()
    return Path(temp.name)


def build_combined_model(panda_xml=PANDA_XML):
    panda_xml = Path(panda_xml)
    if not panda_xml.exists():
        raise FileNotFoundError(f"Panda XML not found: {panda_xml.resolve()}")

    passive_xml = make_passive_xml(panda_xml)

    try:
        parent = mj.MjSpec.from_string("""
        <mujoco model="dual_panda">
            <compiler angle="radian"/>
            <option timestep="0.002" integrator="implicitfast"/>
            <visual><global offwidth="1920" offheight="1080"/></visual>
            <worldbody>
                <light name="top_light" pos="0 0 3" dir="0 0 -1"/>
                <geom name="floor" type="plane" size="3 3 0.1" rgba="0.75 0.75 0.75 1"/>
            </worldbody>
        </mujoco>
        """)

        master_spec = mj.MjSpec.from_file(str(panda_xml))
        follower_spec = mj.MjSpec.from_file(str(passive_xml))

        master_frame = parent.worldbody.add_frame()
        master_frame.pos = MASTER_POS.tolist()
        follower_frame = parent.worldbody.add_frame()
        follower_frame.pos = FOLLOWER_POS.tolist()

        parent.attach(master_spec, frame=master_frame, prefix=MASTER_PREFIX)
        parent.attach(follower_spec, frame=follower_frame, prefix=FOLLOWER_PREFIX)

        model = parent.compile()
    finally:
        passive_xml.unlink(missing_ok=True)

    if model.nu == 0:
        raise RuntimeError("Master actuators were not loaded.")

    return model, mj.MjData(model)


# ============================================================
# Torch-only Newton-Euler inverse dynamics
# ============================================================

class TorchRNEA:
    """
    World-coordinate recursive Newton-Euler algorithm in PyTorch.

    Uses MuJoCo's current kinematic transforms (xpos, xipos, ximat, xanchor,
    xaxis) and inertial parameters, with the recursion done in PyTorch.
    No mj_inverse() is used.

    IMPORTANT: the kinematics in `data` must correspond to the state you want
    the dynamics evaluated at -> call mj_forward / mj_kinematics first.
    (After mj_step the cached xpos etc. belong to the *previous* state.)

    Returned torque is what MuJoCo calls the joint-space force required to
    realise (qvel, qacc):  M qacc + C qvel + g   INCLUDING joint armature
    (rotor inertia), which MuJoCo folds into M.  Joint damping / springs are
    NOT included (they live in data.qfrc_passive).
    """

    def __init__(self, model: mj.MjModel, root_body: int = None, device=DEVICE):
        self.model = model
        self.device = device
        self.nbody = model.nbody
        self.nv = model.nv

        self.gravity = torch_vec(model.opt.gravity)
        self.body_parent = model.body_parentid.copy()
        self.body_mass = torch_vec(model.body_mass)
        self.body_inertia = torch_vec(model.body_inertia)
        self.armature = torch_vec(model.dof_armature)

        # Only run the recursion over one robot's kinematic tree.
        if root_body is None:
            self.bodies = list(range(1, self.nbody))
        else:
            self.bodies = [b for b in range(1, self.nbody)
                           if model.body_rootid[b] == model.body_rootid[root_body]]

        self._zero = torch.zeros(3, dtype=TORCH_DTYPE, device=device)

    def compute(self, data: mj.MjData, qvel: np.ndarray, qacc: np.ndarray):
        """
        Args:
            data: MuJoCo data whose kinematics are current (after mj_forward).
            qvel: generalized velocity to evaluate at, shape (nv,).
            qacc: generalized acceleration to realise, shape (nv,).
        Returns:
            Generalized inverse-dynamics force, shape (nv,) (torch).
        """
        model = self.model
        qvel = torch_vec(qvel)
        qacc = torch_vec(qacc)

        xpos = torch_vec(data.xpos)
        xipos = torch_vec(data.xipos)
        ximat = torch_vec(data.ximat).reshape(-1, 3, 3)
        xanchor = torch_vec(data.xanchor)
        xaxis = torch_vec(data.xaxis)

        z = self._zero
        omega = [z] * self.nbody
        alpha = [z] * self.nbody
        acc = [z] * self.nbody
        force = [z] * self.nbody
        moment = [z] * self.nbody

        tau = torch.zeros(self.nv, dtype=TORCH_DTYPE, device=self.device)

        # ---- Forward recursion: velocities and accelerations ----
        for b in self.bodies:
            p = self.body_parent[b]
            p_body, p_parent = xpos[b], xpos[p]
            w_p, a_p, acc_p = omega[p], alpha[p], acc[p]

            jid = model.body_jntadr[b]
            if jid >= 0:
                dof = model.jnt_dofadr[jid]
                axis, anchor = xaxis[jid], xanchor[jid]
                qd, qdd = qvel[dof], qacc[dof]

                omega[b] = w_p + axis * qd
                alpha[b] = a_p + axis * qdd + cross(w_p, axis * qd)

                r_anchor = anchor - p_parent
                a_anchor = acc_p + cross(a_p, r_anchor) + cross(w_p, cross(w_p, r_anchor))

                r_body = p_body - anchor
                acc[b] = a_anchor + cross(alpha[b], r_body) + cross(omega[b], cross(omega[b], r_body))
            else:
                r_body = p_body - p_parent
                omega[b] = w_p
                alpha[b] = a_p
                acc[b] = acc_p + cross(a_p, r_body) + cross(w_p, cross(w_p, r_body))

        # ---- Per-body inertial wrench (about body origin, world frame) ----
        for b in self.bodies:
            mass = self.body_mass[b]
            if mass == 0:
                continue

            r_com = xipos[b] - xpos[b]
            w, a = omega[b], alpha[b]

            a_com = acc[b] + cross(a, r_com) + cross(w, cross(w, r_com))
            f = mass * (a_com - self.gravity)

            R = ximat[b]
            I_world = R @ torch.diag(self.body_inertia[b]) @ R.T
            n_com = I_world @ a + cross(w, I_world @ w)

            force[b] = f
            moment[b] = n_com + cross(r_com, f)

        # ---- Backward recursion: accumulate child wrenches ----
        for b in reversed(self.bodies):
            p = self.body_parent[b]
            p_body, p_parent = xpos[b], xpos[p]
            f, n = force[b], moment[b]

            jid = model.body_jntadr[b]
            if jid >= 0:
                dof = model.jnt_dofadr[jid]
                axis, anchor = xaxis[jid], xanchor[jid]
                n_anchor = n + cross(p_body - anchor, f)
                tau[dof] = torch.dot(axis, n_anchor)

            moment[p] = moment[p] + n + cross(p_body - p_parent, f)
            force[p] = force[p] + f

        # Rotor inertia (armature) is part of MuJoCo's mass matrix diagonal.
        return tau + self.armature * qacc


# ============================================================
# Master: actuator mapping + torque -> ctrl
# ============================================================

def get_master_actuator_map(model, master_joint_ids):
    """
    joint_id -> (actuator_id, gear, gain, bias0, bias1, bias2)

    Only JOINT-transmission actuators are considered. (The gripper actuator
    uses a TENDON transmission; its trnid is a tendon id, which must not be
    mistaken for a joint id.)

    Panda actuators are position servos:
        force = gain*ctrl + bias0 + bias1*q + bias2*qd     (biastype affine)
    """
    result = {}
    for a in range(model.nu):
        if model.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT:
            continue
        jid = int(model.actuator_trnid[a, 0])
        if jid not in master_joint_ids:
            continue
        if (model.actuator_gaintype[a] != mj.mjtGain.mjGAIN_FIXED or
                model.actuator_biastype[a] != mj.mjtBias.mjBIAS_AFFINE):
            raise RuntimeError(f"Actuator {a}: expected fixed gain + affine bias.")
        gear = float(model.actuator_gear[a, 0])
        gain = float(model.actuator_gainprm[a, 0])
        if abs(gear) < 1e-12 or abs(gain) < 1e-12:
            raise RuntimeError(f"Actuator {a} has zero gear/gain.")
        b0, b1, b2 = (float(x) for x in model.actuator_biasprm[a, :3])
        result[jid] = (a, gear, gain, b0, b1, b2)

    missing = [j for j in master_joint_ids if j not in result]
    if missing:
        raise RuntimeError(f"No joint actuator found for master joints: {missing}")
    return result


def apply_master_torque(model, data, master_joint_ids, master_qpos_ids, master_dof_ids,
                        q_des, qd_des, actuator_map):
    """Joint PD + bias compensation, realised through the position-servo ctrl."""
    q = data.qpos[master_qpos_ids]
    qd = data.qvel[master_dof_ids]

    tau = KP * (q_des - q) + KD * (qd_des - qd) + data.qfrc_bias[master_dof_ids]

    for i, jid in enumerate(master_joint_ids):
        a, gear, gain, b0, b1, b2 = actuator_map[jid]
        # invert  gear*(gain*ctrl + b0 + b1*q + b2*qd) = tau
        ctrl = (tau[i] / gear - b0 - b1 * q[i] - b2 * qd[i]) / gain
        if model.actuator_ctrllimited[a]:
            lo, hi = model.actuator_ctrlrange[a]
            ctrl = np.clip(ctrl, lo, hi)
        data.ctrl[a] = ctrl


# ============================================================
# Follower: computed-torque control via RNEA -> qfrc_applied
# ============================================================

def apply_follower_torque(model, data, rnea,
                          master_qpos_ids, master_dof_ids,
                          follower_qpos_ids, follower_dof_ids,
                          qacc_master,
                          m_finger_q, f_finger_q, f_finger_dof):
    """
    Must be called after mj_forward() at the current state, so that
    data.xpos/xaxis/... and data.qfrc_passive match (q_f, qvel_f).
    """
    q_m = data.qpos[master_qpos_ids]
    qd_m = data.qvel[master_dof_ids]
    q_f = data.qpos[follower_qpos_ids]
    qd_f = data.qvel[follower_dof_ids]

    # Desired follower acceleration: master feed-forward + PD on the tracking error.
    qacc_cmd = qacc_master + FOLLOWER_KP * (q_m - q_f) + FOLLOWER_KD * (qd_m - qd_f)

    # RNEA at the follower's OWN state, realising qacc_cmd.
    qvel_full = np.zeros(model.nv)
    qacc_full = np.zeros(model.nv)
    qvel_full[follower_dof_ids] = qd_f
    qacc_full[follower_dof_ids] = qacc_cmd
    tau = rnea.compute(data, qvel_full, qacc_full)[follower_dof_ids].detach().cpu().numpy()

    # M qacc + bias = applied + passive   ->   applied = RNEA - passive
    data.qfrc_applied[follower_dof_ids] = tau - data.qfrc_passive[follower_dof_ids]

    # Hold the follower's (non-RNEA) finger joints at the master's finger positions.
    qf = data.qpos[f_finger_q]
    qdf = data.qvel[f_finger_dof]
    data.qfrc_applied[f_finger_dof] = (FINGER_KP * (m_finger_q - qf) - FINGER_KD * qdf
                                       - data.qfrc_passive[f_finger_dof])


# ============================================================
# Main simulation
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=str, default=str(PANDA_XML))
    ap.add_argument("--headless", action="store_true", help="no viewer; print tracking stats")
    ap.add_argument("--duration", type=float, default=10.0, help="seconds (headless)")
    args = ap.parse_args()

    model, data = build_combined_model(args.xml)
    print(f"Combined model: nq={model.nq} nv={model.nv} nu={model.nu}")

    master_jids = get_joint_ids(model, MASTER_PREFIX, JOINT_NAMES)
    follower_jids = get_joint_ids(model, FOLLOWER_PREFIX, JOINT_NAMES)
    m_qpos, m_dof = get_qpos_dof_ids(model, master_jids)
    f_qpos, f_dof = get_qpos_dof_ids(model, follower_jids)

    m_fing_jids = get_joint_ids(model, MASTER_PREFIX, FINGER_NAMES)
    f_fing_jids = get_joint_ids(model, FOLLOWER_PREFIX, FINGER_NAMES)
    m_fing_q, _ = get_qpos_dof_ids(model, m_fing_jids)
    f_fing_q, f_fing_dof = get_qpos_dof_ids(model, f_fing_jids)

    master_ee = MASTER_PREFIX + EE_SITE
    follower_ee = FOLLOWER_PREFIX + EE_SITE
    get_id(model, mj.mjtObj.mjOBJ_SITE, master_ee)
    m_ee_id = get_id(model, mj.mjtObj.mjOBJ_SITE, master_ee)
    f_ee_id = get_id(model, mj.mjtObj.mjOBJ_SITE, follower_ee)

    actuator_map = get_master_actuator_map(model, master_jids)
    gripper_act = get_id(model, mj.mjtObj.mjOBJ_ACTUATOR, MASTER_PREFIX + GRIPPER_ACT)

    # Both robots start at the same configuration (home pose, gripper open).
    data.qpos[m_qpos] = HOME_Q
    data.qpos[f_qpos] = HOME_Q
    data.qpos[m_fing_q] = FINGER_OPEN_Q
    data.qpos[f_fing_q] = FINGER_OPEN_Q
    data.ctrl[gripper_act] = GRIPPER_OPEN_CTRL
    mj.mj_forward(model, data)

    # Mink setup (master end effector).
    configuration = mink.Configuration(model)
    configuration.update(data.qpos)
    task = mink.FrameTask(frame_name=master_ee, frame_type="site",
                          position_cost=1.0, orientation_cost=0.0, gain=1.0)
    start_pose = configuration.get_transform_frame_to_world(master_ee, "site")

    rnea = TorchRNEA(model, root_body=model.body(FOLLOWER_PREFIX + "link0").id)

    stats = {"t": [], "q_err": [], "ee_err": []}

    def step_once():
        # 1. Master reference: Mink figure-eight ----
        configuration.update(data.qpos)
        phase = 2.0 * np.pi * TRAJ_FREQ * data.time
        offset = np.array([TRAJ_A * np.sin(phase), TRAJ_B * np.sin(2.0 * phase), 0.0])
        task.set_target(mink.SE3.from_translation(offset) @ start_pose)
        velocity = mink.solve_ik(configuration, [task], DT, solver="daqp")
        configuration.integrate_inplace(velocity, DT)
        q_des = configuration.q[m_qpos].copy()
        qd_des = velocity[m_dof].copy()

        # 2. Forward kinematics/dynamics at the CURRENT state (gives qfrc_bias) ----
        mj.mj_forward(model, data)

        # 3. Master command, then re-run forward so data.qacc is the
        # master's acceleration for THIS step's ctrl ----
        apply_master_torque(model, data, master_jids, m_qpos, m_dof,
                            q_des, qd_des, actuator_map)
        mj.mj_forward(model, data)
        qacc_master = data.qacc[m_dof].copy()

        # 4. Follower: computed-torque via RNEA -> qfrc_applied ----
        # (kinematics / qfrc_passive in `data` are current for this state)
        apply_follower_torque(model, data, rnea,
                              m_qpos, m_dof, f_qpos, f_dof,
                              qacc_master,
                              data.qpos[m_fing_q].copy(), f_fing_q, f_fing_dof)

        # 5. One physics step for the single combined model ----
        mj.mj_step(model, data)

        # 6. Diagnostics ----
        q_err = np.abs(data.qpos[m_qpos] - data.qpos[f_qpos]).max()
        ee_m = data.site_xpos[m_ee_id] - MASTER_POS
        ee_f = data.site_xpos[f_ee_id] - FOLLOWER_POS
        return q_err, np.linalg.norm(ee_m - ee_f)

    if args.headless:
        n = int(args.duration / DT)
        for k in range(n):
            q_err, ee_err = step_once()
            stats["t"].append(data.time);
            stats["q_err"].append(q_err);
            stats["ee_err"].append(ee_err)
            if k % int(1.0 / DT) == 0:
                print(f"t={data.time:5.2f}s  max|q_m-q_f|={q_err:.2e} rad   |ee_m-ee_f|={1e3 * ee_err:.3f} mm")
        qe, ee = np.array(stats["q_err"]), np.array(stats["ee_err"])
        print(f"\nOver {args.duration:.1f}s: max joint err {qe.max():.2e} rad, "
              f"RMS ee err {1e3 * np.sqrt((ee ** 2).mean()):.3f} mm, max ee err {1e3 * ee.max():.3f} mm")
        return

    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        last_print = 0.0
        while viewer.is_running():
            t0 = time.perf_counter()
            q_err, ee_err = step_once()
            viewer.sync()
            if data.time - last_print >= 1.0:
                last_print = data.time
                print(f"t={data.time:5.1f}s  max|q_m-q_f|={q_err:.2e} rad   "
                      f"|ee_m-ee_f|={1e3 * ee_err:.3f} mm")
            remaining = DT - (time.perf_counter() - t0)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
