"""Whole-Body Floating-Base Torque Controller (WBC-QP) driving real MuJoCo mj_step lifts."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from qpsolvers import solve_qp
from scipy.spatial.transform import Rotation

from rigfit.equipment import press_handle_line
from rigfit.musculoskeletal import (
    FRICTION_MU,
    HAND_CHAIN_PREFIXES,
    R_MJ_TO_RENDER,
    friction_pyramid_rows,
    render_to_mj_mat,
    tangent_basis,
    unit,
)
from rigfit.sim_world import SimWorld, sole_drops, sole_points

LEG_JOINT_PREFIXES = ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle", "mtp_angle")
FORM_HORIZON_S = 0.05  # look-ahead over which the form ranges must hold under the commanded acceleration
FORM_BRACE_ACC = 80.0  # rad/s^2 at which a joint's full actuator strength braces it against leaving its form range
CONTROL_STEPS = 3  # sim steps each torque command is held for
HANDLE_TURN_JOINTS = ("shoulder_rot", "pro_sup", "deviation", "flexion")  # turn a pressed handle without moving the elbow its line runs along
PLANTED_MIN_FN_N = 40.0  # load each planted support body keeps bearing


@dataclass
class ControlTarget:
    """Instantaneous physical control objectives for one WBC-QP tick inside mj_step."""

    q_hinge_ref: np.ndarray  # (n_body_dofs - 6,) desired internal body joint angles (rad)
    q_hinge_w: np.ndarray  # (n_body_dofs - 6,) per-joint tracking weights
    pelvis_rot_r: np.ndarray | None = None
    pelvis_rot_w: float = 0.0
    pelvis_z_mj: float | None = None
    pelvis_z_w: float = 0.0
    com_xy_mj: np.ndarray | None = None
    com_xy_w: float = 0.0
    bar_pos_r: np.ndarray | None = None
    bar_pos_w: np.ndarray | None = None
    bar_vel_r: np.ndarray | None = None  # the bar target's own velocity, fed forward so the bar keeps pace with it
    bar_level_w: float = 0.0
    bar_roll_w: float | None = None  # shaft-spin damping; defaults to bar_level_w, lighter when a bar turns over overhead
    bar_yaw_free: bool = False  # keep the bar horizontal without resisting yaw when twisting the torso under a back rack
    handle_line: str = ""  # pressed dumbbells keep their handles on this line (see press_handle_line)
    handle_line_w: float = 0.0
    hand_targets_r: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    chin_y_r: float | None = None
    chin_y_w: float = 0.0
    chin_vel: float = 0.0  # the chin target's own vertical speed, fed forward
    site_targets_r: dict[str, tuple[np.ndarray, float]] | None = None  # landmarks led along a path, as a swinging foot
    site_vel_r: dict[str, np.ndarray] | None = None  # those path targets' own velocities, fed forward
    support_bodies: tuple[str, ...] = ("calcn_l", "calcn_r")
    symmetric: bool = False
    arm_symmetric: bool = False  # only the arms mirror: a bilateral hold in an asymmetric stance
    moving_supports: bool = False  # feet ride moving pedals rather than a fixed floor
    form_bounds: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # hinge indices, min and max (rad)
    form_gain: float = 1.0  # share of the form brace applied


class WholeBodyController:
    """Floating-base inverse-dynamics WBC-QP outputting ONLY the internal human joint torques."""

    def __init__(self, world: SimWorld) -> None:
        self.world = world
        self.bid_pelvis = world.myo.bid_pelvis
        self.r_pelvis_stand = world.myo.r_pelvis_stand
        self.m_full = np.zeros((world.model.nv, world.model.nv), dtype=np.float64)
        self.hinge_qadrs = world.myo.body_hinge_qadrs
        self.handle_lines: dict[str, tuple[float, np.ndarray]] = {}  # each hand's last handle line and when, to feed its turn forward
        # Arms, whose form brace gets the strength floor
        # The shoulder girdle carries the arm, so a freed girdle is in the grip chain too
        self.arm_hinge = np.array([n.startswith((*HAND_CHAIN_PREFIXES, "girdle_")) for n in world.myo.ind_body_dof_names[6:]])
        # Each leg's hinges, by side, whose chain a planted foot closes
        self.leg_side = np.array([n[-1] if n.startswith(LEG_JOINT_PREFIXES) else "" for n in world.myo.ind_body_dof_names[6:]])
        # The spine's hinges, whose chain a seated or lying pelvis closes
        self.spine_hinge = np.array([n in ("flex_extension", "lat_bending", "axial_rotation") for n in world.myo.ind_body_dof_names[6:]])
        # Precompute symmetric bilateral hinge pairs (qadr_l, qadr_r, col_l, col_r, sign)
        self.sym_pairs, self.sym_zeros = world.myo.symmetry_pairs
        self._brace_last: tuple[np.ndarray, np.ndarray] | None = None  # the braced joints' velocities and brace torques on the last step
        # implicitfast integrates joint damping D implicitly: a step realizes (M + h·D)·qacc = τ − bias + qfrc_passive
        self.m_damp = world.model.opt.timestep * np.diag(world.model.dof_damping)

    def _collect_active_contacts(
        self, support_bodies: tuple[str, ...]
    ) -> tuple[
        list[tuple[int, np.ndarray, np.ndarray, bool]],
        list[tuple[int, np.ndarray, np.ndarray]],
        list[tuple[int, int, np.ndarray, np.ndarray]],
    ]:
        """Collect real physical contacts from data.contact: human-world, bar-world, and between two moving bodies."""
        w = self.world
        model, data = w.model, w.data
        human_world: list[tuple[int, np.ndarray, np.ndarray, bool]] = [
            (bid, data.site_xpos[sid].copy(), np.array([0.0, 0.0, 1.0]), True)
            for bid, sid in w.world_anchor_sites
        ] + [
            (bid, data.site_xpos[ws].copy(), np.array([0.0, 0.0, 1.0]), True)
            for eq_id, bid, _, _, _, ws in getattr(w, "bar_top_anchors", ())
            if data.eq_active[eq_id]
        ] + (
            [(self.bid_pelvis, data.site_xpos[w.seat_pin_site].copy(), np.array([0.0, 0.0, 1.0]), False)]
            if getattr(w, "seat_pin_site", -1) >= 0
            else []
        )
        bar_world: list[tuple[int, np.ndarray, np.ndarray]] = []
        human_bar: list[tuple[int, int, np.ndarray, np.ndarray]] = []  # (body, other body, point, normal towards the other)
        human_self: list[tuple[int, int, np.ndarray, np.ndarray]] = []

        seen_hw: set[tuple[int, int, int]] = set()
        seen_bw: set[tuple[int, int]] = set()
        seen_hb: set[tuple[int, int]] = set()
        pedal_ids = getattr(w, "pedal_body_ids", ())
        # By geom pair, deepest first within one: float noise reorders a pair's contacts, and the merges and caps below keep the first
        for i in sorted(range(data.ncon), key=lambda i: (data.contact[i].geom1, data.contact[i].geom2, data.contact[i].dist)):
            c = data.contact[i]
            b1 = int(model.geom_bodyid[int(c.geom1)])
            b2 = int(model.geom_bodyid[int(c.geom2)])
            pos = c.pos.copy()
            # MuJoCo contact normal c.frame[:3] always points from geom1 -> geom2
            w1 = b1 == 0 or b1 in pedal_ids
            w2 = b2 == 0 or b2 in pedal_ids
            if w1 ^ w2:
                other = b2 if w1 else b1
                nrm_on_other = unit((c.frame[:3] if w1 else -c.frame[:3]).copy())
                if w.has_barbell and other == w.bar_body_id:
                    bkey = (round(pos[0] * 20), round(pos[1] * 20))
                    if bkey not in seen_bw:
                        seen_bw.add(bkey)
                        bar_world.append((w.bar_body_id, pos, nrm_on_other))
                elif other > 0:
                    key = (other, round(pos[0] * 40), round(pos[1] * 40))
                    if key not in seen_hw:
                        seen_hw.add(key)
                        human_world.append((other, pos, nrm_on_other, False))
            elif w.has_barbell and (b1 == w.bar_body_id or b2 == w.bar_body_id):
                hbid = b2 if b1 == w.bar_body_id else b1
                nrm_to_bar = unit((-c.frame[:3] if b1 == w.bar_body_id else c.frame[:3]).copy())
                hkey = (hbid, round(pos[0] * 20))
                if hkey not in seen_hb:
                    seen_hb.add(hkey)
                    human_bar.append((hbid, w.bar_body_id, pos, nrm_to_bar))
            elif b1 != b2:
                # A held dumbbell's heads against the trunk or legs: the controller must know what they press
                human_self.append((b1, b2, pos, unit(c.frame[:3].copy())))

        # Skin hulls touch in many places: keep a few per body, but every body: a total cap let a fist's knuckles crowd out the planted toes
        per_body: dict[int, int] = {}
        kept: list[tuple[int, np.ndarray, np.ndarray, bool]] = []
        for c in human_world:
            if c[3] or per_body.get(c[0], 0) < 3:
                per_body[c[0]] = per_body.get(c[0], 0) + 1
                kept.append(c)
        human_world = kept
        bar_world = bar_world[:4]
        # Keep up to two contacts per body pair so bilateral knee-on-arm holds represent both sides
        pair_cnt: dict[tuple[int, int], int] = {}
        kept_self = []
        for c in human_self:
            pk = (min(c[0], c[1]), max(c[0], c[1]))
            if pair_cnt.get(pk, 0) < 2:
                pair_cnt[pk] = pair_cnt.get(pk, 0) + 1
                kept_self.append(c)
        human_bar = human_bar[:3] + kept_self[:6]

        if not human_world:
            for bname in support_bodies:
                bid = w.myo.body_id(bname)
                human_world.append((bid, data.xpos[bid].copy(), np.array([0.0, 0.0, 1.0]), False))

        return human_world, bar_world, human_bar

    def compute_torques(self, target: ControlTarget, qfrc_ext_full: np.ndarray | None = None) -> np.ndarray:
        """Solve floating-base inverse-dynamics WBC-QP; return ONLY the internal human joint torques."""
        w = self.world
        model, data = w.model, w.data
        nb = w.myo.n_body_dofs
        # The contacts, constraints and kinematics of the state the next step starts from
        mujoco.mj_forward(model, data)
        mujoco.mj_fullM(model, data, self.m_full)
        p_mat = w.coupling_jacobian(data.qpos)
        n_red = w.n_red_dofs
        bar_ndof = w.bar_ndof

        m_plain = p_mat.T @ self.m_full @ p_mat
        m_red = self._held_inertia(m_plain, p_mat.T @ self.m_damp @ p_mat)
        # MuJoCo resolves constraints on its undamped acceleration M⁻¹·F, which the held force F = M_held·qdd sets
        acc0 = np.linalg.solve(m_plain, m_red)
        b_red = p_mat.T @ (data.qfrc_bias - data.qfrc_passive)
        if qfrc_ext_full is not None:
            b_red = b_red - (p_mat.T @ qfrc_ext_full)
        qvel_red = data.qvel[w.red_dof_adrs]

        contacts, bar_world_cons, human_bar_cons = self._collect_active_contacts(target.support_bodies)
        n_con, n_bw, n_hb = len(contacts), len(bar_world_cons), len(human_bar_cons)

        grip_eqs: list[tuple[np.ndarray, np.ndarray]] = []
        if w.has_barbell or w.has_rolling_bars:
            for s_hand, s_bar in w.hand_bar_site_pairs:
                jh = np.zeros((3, model.nv), dtype=np.float64)
                jb = np.zeros((3, model.nv), dtype=np.float64)
                mujoco.mj_jacSite(model, data, jh, None, s_hand)
                mujoco.mj_jacSite(model, data, jb, None, s_bar)
                grip_eqs.append(((jh - jb) @ p_mat, data.site_xpos[s_hand] - data.site_xpos[s_bar]))
            for s_body, s_bar in w.bar_mount_pairs:
                j1 = np.zeros((3, model.nv), dtype=np.float64)
                j2 = np.zeros((3, model.nv), dtype=np.float64)
                mujoco.mj_jacSite(model, data, j1, None, s_body)
                mujoco.mj_jacSite(model, data, j2, None, s_bar)
                grip_eqs.append(((j1 - j2) @ p_mat, data.site_xpos[s_body] - data.site_xpos[s_bar]))

        # A lever link holds its handle a fixed distance from a point on the lever's axis
        for eq, ten, axis_site, grip_site in w.lever_links:
            jh = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacSite(model, data, jh, None, grip_site)
            n = unit(data.site_xpos[grip_site] - data.site_xpos[axis_site])
            grip_eqs.append((n[None, :] @ jh @ p_mat, np.array([data.ten_length[ten] - model.tendon_length0[ten] - model.eq_data[eq, 0]])))
        g_off = np.concatenate([[0], np.cumsum([len(e) for _, e in grip_eqs])]).astype(int)
        n_unact = 6 + bar_ndof
        support_bids = {
            int(bid)
            for bn in target.support_bodies
            if (bid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn)) >= 0
        }
        # Planted supports and holds are hard contacts: they don't move, and their forces are whatever keeps them so
        held = [ci for ci, (bid, _, _, bilat) in enumerate(contacts) if bilat or (bid in support_bids and not target.moving_supports)]
        n_hold = 3 * len(held) + g_off[-1]
        off_con = n_red
        off_bw = off_con + 3 * n_con
        off_hb = off_bw + 3 * n_bw
        off_grip = off_hb + 3 * n_hb
        off_slack = off_grip + g_off[-1]
        off_hold = off_slack + n_unact
        n_var = off_hold + n_hold

        j_con_list: list[tuple[np.ndarray, np.ndarray, bool]] = []
        for bid, pos, normal, bilat in contacts:
            jp = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jac(model, data, jp, None, pos, bid)
            j_con_list.append((jp @ p_mat, tangent_basis(normal), bilat))

        j_bw_list: list[tuple[np.ndarray, np.ndarray]] = []
        for bid, pos, normal in bar_world_cons:
            jp = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jac(model, data, jp, None, pos, bid)
            j_bw_list.append((jp @ p_mat, tangent_basis(normal)))

        j_hb_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for hbid, obid, pos, nrm_to_other in human_bar_cons:
            jh = np.zeros((3, model.nv), dtype=np.float64)
            jb = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jac(model, data, jh, None, pos, hbid)
            mujoco.mj_jac(model, data, jb, None, pos, obid)
            j_hb_list.append((jh @ p_mat, jb @ p_mat, tangent_basis(nrm_to_other)))

        # Unactuated human root (0:6) + unactuated barbell (nb : nb + bar_ndof)
        a_eq = np.zeros((n_unact, n_var), dtype=np.float64)
        b_eq = np.zeros(n_unact, dtype=np.float64)

        a_eq[0:6, :n_red] = m_red[0:6, :]
        b_eq[0:6] = -b_red[0:6]
        for ci, (jc_red, basis, _) in enumerate(j_con_list):
            a_eq[0:6, off_con + 3 * ci : off_con + 3 * ci + 3] = -(jc_red[:, 0:6].T @ basis)
        for hi, (jh_red, jb_red, basis) in enumerate(j_hb_list):
            a_eq[0:6, off_hb + 3 * hi : off_hb + 3 * hi + 3] = (jh_red - jb_red)[:, 0:6].T @ basis
        for gi, (jg_red, _) in enumerate(grip_eqs):
            a_eq[0:6, off_grip + g_off[gi] : off_grip + g_off[gi + 1]] = -jg_red[:, 0:6].T

        if (w.has_barbell or w.has_rolling_bars) and bar_ndof > 0:
            r0, r1 = nb, nb + bar_ndof
            a_eq[6:n_unact, :n_red] = m_red[r0:r1, :]
            b_eq[6:n_unact] = -b_red[r0:r1]
            for bi, (jbw_red, basis) in enumerate(j_bw_list):
                a_eq[6:n_unact, off_bw + 3 * bi : off_bw + 3 * bi + 3] = -(jbw_red[:, r0:r1].T @ basis)
            for hi, (_, jb_red, basis) in enumerate(j_hb_list):
                a_eq[6:n_unact, off_hb + 3 * hi : off_hb + 3 * hi + 3] = -(jb_red[:, r0:r1].T @ basis)
            for gi, (jg_red, _) in enumerate(grip_eqs):
                a_eq[6:n_unact, off_grip + g_off[gi] : off_grip + g_off[gi + 1]] = -jg_red[:, r0:r1].T

        a_eq[:, off_slack:off_hold] = np.eye(n_unact)

        a_hold = np.zeros((n_hold, n_var), dtype=np.float64)
        b_hold = np.zeros(n_hold, dtype=np.float64)
        for k, ci in enumerate(held):
            jc_red = j_con_list[ci][0]
            a_hold[3 * k : 3 * k + 3, :n_red] = jc_red @ acc0
            b_hold[3 * k : 3 * k + 3] = -18.0 * (jc_red @ qvel_red)
        for gi, (jg_red, err) in enumerate(grip_eqs):
            r0, r1 = 3 * len(held) + g_off[gi], 3 * len(held) + g_off[gi + 1]
            a_hold[r0:r1, :n_red] = jg_red @ acc0
            b_hold[r0:r1] = -140.0 * err - 24.0 * (jg_red @ qvel_red)
        a_hold[:, off_hold:] = np.eye(n_hold)
        a_eq, b_eq = np.vstack([a_eq, a_hold]), np.concatenate([b_eq, b_hold])

        diag_reg = np.zeros(n_var, dtype=np.float64)
        diag_reg[:n_red] = 0.04
        diag_reg[off_con:off_hb] = 1e-4
        diag_reg[off_hb:off_grip] = 5e-4
        diag_reg[off_grip:off_slack] = 5e-5
        diag_reg[off_slack:] = 1e6
        h_mat = np.diag(diag_reg)
        g_vec = np.zeros(n_var, dtype=np.float64)

        # Accumulate directly into top-left (n_red, n_red) block with zero padded allocations
        def add_red_quad(jac_red: np.ndarray, target_val: np.ndarray, weights: np.ndarray | float) -> None:
            wt = np.broadcast_to(np.asarray(weights, dtype=np.float64), target_val.shape)
            wj = jac_red * wt[:, None]
            h_mat[:n_red, :n_red] += wj.T @ wj
            g_vec[:n_red] -= wj.T @ (target_val * wt)

        # 1. Combined CoM horizontal balance
        if target.com_xy_mj is not None and target.com_xy_w > 0.0:
            com_pos, com_vel, j_com_full = w.combined_com_mj()
            a_com_des = 65.0 * (target.com_xy_mj - com_pos[:2]) - 16.0 * com_vel[:2]
            add_red_quad(j_com_full[:2, :] @ p_mat, a_com_des, target.com_xy_w)

        # 2. Pelvis height & orientation tracking
        if target.pelvis_z_mj is not None and target.pelvis_z_w > 0.0:
            jp_pel = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacBody(model, data, jp_pel, None, self.bid_pelvis)
            jz = jp_pel[2:3, :] @ p_mat
            az_des = 55.0 * (target.pelvis_z_mj - float(data.xpos[self.bid_pelvis, 2])) - 15.0 * float((jz @ qvel_red)[0])
            add_red_quad(jz, np.array([az_des]), target.pelvis_z_w)

        if target.pelvis_rot_r is not None and target.pelvis_rot_w > 0.0:
            r_des_mj = render_to_mj_mat(target.pelvis_rot_r) @ self.r_pelvis_stand
            e_ori_mj = Rotation.from_matrix(r_des_mj @ data.xmat[self.bid_pelvis].reshape(3, 3).T).as_rotvec()
            jr_pel = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacBody(model, data, None, jr_pel, self.bid_pelvis)
            jr_r = R_MJ_TO_RENDER @ (jr_pel @ p_mat)
            e_ori_r = R_MJ_TO_RENDER @ e_ori_mj
            w_pel = (
                np.array([target.pelvis_rot_w, max(target.pelvis_rot_w, 48.0), max(target.pelvis_rot_w, 48.0)])
                if target.symmetric
                else target.pelvis_rot_w
            )
            add_red_quad(jr_r, 70.0 * e_ori_r - 16.0 * (jr_r @ qvel_red), w_pel)

        # 3. Barbell tracking
        if w.has_barbell and target.bar_pos_r is not None and target.bar_pos_w is not None:
            jb = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacBody(model, data, jb, None, w.bar_body_id)
            jb_r = R_MJ_TO_RENDER @ (jb @ p_mat)
            v_tgt = target.bar_vel_r if target.bar_vel_r is not None else np.zeros(3)
            a_bar_des = 75.0 * (target.bar_pos_r - w.bar_pos_render()) + 18.0 * (v_tgt - jb_r @ qvel_red)
            add_red_quad(jb_r, a_bar_des, target.bar_pos_w)

        if w.has_barbell and not w.is_smith and target.bar_level_w > 0.0:
            r_bar = data.xmat[w.bar_body_id].reshape(3, 3)
            if w.is_trap_bar:
                e_lvl = Rotation.from_matrix(r_bar.T).as_rotvec()
            else:
                x_cur = r_bar[:, 0]
                if target.bar_yaw_free:
                    e_lvl = np.cross(x_cur, unit(np.array([x_cur[0], x_cur[1], 0.0])))
                else:
                    e_lvl = np.array([0.0, x_cur[2], -x_cur[1]], dtype=np.float64)
            jr_bar = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacBody(model, data, None, jr_bar, w.bar_body_id)
            jr_red = jr_bar @ p_mat
            w_lvl = target.bar_level_w if target.bar_roll_w is None else np.array([target.bar_roll_w, target.bar_level_w, target.bar_level_w], dtype=np.float64)
            add_red_quad(jr_red, 80.0 * e_lvl - 18.0 * (jr_red @ qvel_red), w_lvl)

        if target.handle_line and target.handle_line_w > 0.0:
            # The forearms turn as the arms move to keep each handle on its line; the elbows stay put, or they would swing to chase a line they set
            for s, g in w.myo.hand_grips.items():
                a = data.xmat[g.body_id].reshape(3, 3) @ g.local_rot[:, 0]
                b = press_handle_line(target.handle_line, lambda n: data.xpos[w.myo.body_id(n)], s)[0]
                b = b if a @ b >= 0.0 else -b
                # The line turns as the arm rises: fed forward, the handle keeps pace with it rather than lagging a damped step behind
                t0, b0 = self.handle_lines.get(s, (data.time, b))
                b_rate = (b - b0) / (data.time - t0) if data.time > t0 else np.zeros(3)
                self.handle_lines[s] = (data.time, b)
                jr_hand = np.zeros((3, model.nv), dtype=np.float64)
                mujoco.mj_jacBody(model, data, None, jr_hand, g.body_id)
                cols = [6 + w.myo.body_hinge_idx[f"{j}_{s}"] for j in HANDLE_TURN_JOINTS]
                j_ax = np.zeros((3, n_red), dtype=np.float64)
                j_ax[:, cols] = np.cross((jr_hand @ p_mat)[:, cols].T, a).T  # d(axis)/dt = omega x axis
                add_red_quad(j_ax, 80.0 * (b - a) + 18.0 * (b_rate - j_ax @ qvel_red), target.handle_line_w)

        # 4. Direct 3D hand tracking
        if target.hand_targets_r:
            for side, (h_tgt_r, h_w_r) in target.hand_targets_r.items():
                sid = w.grip_site_ids[side]
                jh = np.zeros((3, model.nv), dtype=np.float64)
                mujoco.mj_jacSite(model, data, jh, None, sid)
                jh_r = R_MJ_TO_RENDER @ (jh @ p_mat)
                a_h_des = 70.0 * (h_tgt_r - R_MJ_TO_RENDER @ data.site_xpos[sid]) - 16.0 * (jh_r @ qvel_red)
                add_red_quad(jh_r, a_h_des, h_w_r)

        # 5. Landmarks led along a path
        for lname, (tgt_r, wt) in (target.site_targets_r or {}).items():
            lm = w.myo.landmarks[lname]
            p_mj = data.xpos[lm.body_id] + data.xmat[lm.body_id].reshape(3, 3) @ lm.local_pos
            js = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jac(model, data, js, None, p_mj, lm.body_id)
            js_r = R_MJ_TO_RENDER @ (js @ p_mat)
            v_tgt = (target.site_vel_r or {}).get(lname, np.zeros(3))
            add_red_quad(js_r, 70.0 * (tgt_r - R_MJ_TO_RENDER @ p_mj) + 16.0 * (v_tgt - js_r @ qvel_red), wt)

        # 6. Chin vertical height task
        if target.chin_y_r is not None and target.chin_y_w > 0.0:
            lm_chin = w.myo.landmarks["chin"]
            bid_h = lm_chin.body_id
            chin_mj = data.xpos[bid_h] + data.xmat[bid_h].reshape(3, 3) @ lm_chin.local_pos
            jc = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jac(model, data, jc, None, chin_mj, bid_h)
            jz = jc[2:3, :] @ p_mat
            az_des = 65.0 * (target.chin_y_r - float(chin_mj[2])) - 16.0 * (float((jz @ qvel_red)[0]) - target.chin_vel)
            add_red_quad(jz, np.array([az_des]), target.chin_y_w)

        # 7. Internal human joint posture tracking (pure diagonal on 6:nb)
        q_cur = data.qpos[self.hinge_qadrs]
        qd_cur = qvel_red[6:nb]
        qdd_des = 85.0 * (target.q_hinge_ref - q_cur) - 18.0 * qd_cur
        w2_q = target.q_hinge_w * target.q_hinge_w
        h_mat[6:nb, 6:nb] += np.diag(w2_q)
        g_vec[6:nb] -= w2_q * qdd_des

        # 8. Bilateral symmetry coupling in forward dynamics when recipe.motion.symmetric is True (or just the arms)
        sym_pairs = self.sym_pairs if target.symmetric else (w.myo.arm_symmetry_pairs if target.arm_symmetric else [])
        if sym_pairs:
            w_sym = 28.0
            w2_sym = w_sym * w_sym
            for ql, qr, cl, cr, sgn in sym_pairs:
                err_q = float(data.qpos[ql]) - sgn * float(data.qpos[qr])
                err_qd = float(qvel_red[cl]) - sgn * float(qvel_red[cr])
                a_sym = -120.0 * err_q - 24.0 * err_qd
                h_mat[cl, cl] += w2_sym
                h_mat[cr, cr] += w2_sym
                h_mat[cl, cr] -= sgn * w2_sym
                h_mat[cr, cl] -= sgn * w2_sym
                g_vec[cl] -= w2_sym * a_sym
                g_vec[cr] += sgn * w2_sym * a_sym
            for qadr, c0 in self.sym_zeros if target.symmetric else ():
                a_z = -120.0 * float(data.qpos[qadr]) - 24.0 * float(qvel_red[c0])
                h_mat[c0, c0] += w2_sym
                g_vec[c0] -= w2_sym * a_z

        g_rows: list[np.ndarray] = []
        h_rows: list[float] = []
        lb = np.full(n_var, -np.inf, dtype=np.float64)
        ub = np.full(n_var, np.inf, dtype=np.float64)

        def add_cone(c0: int, max_fn: float) -> None:
            lb[c0] = 0.0
            ub[c0] = max_fn
            # The pyramid inscribed in the friction cone: per axis at mu, its corners plan shear 1.4x past what holds and planted soles slip
            g_rows.extend(friction_pyramid_rows(n_var, c0, FRICTION_MU / np.sqrt(2.0)))
            h_rows.extend([0.0] * 4)

        # Each planted support body keeps bearing load, so the support stays flat instead of rocking onto an edge
        bearing: dict[int, list[int]] = {}
        for ci in held:
            if not contacts[ci][3]:
                bearing.setdefault(contacts[ci][0], []).append(ci)
        for cis in bearing.values():
            row = np.zeros(n_var, dtype=np.float64)
            row[[off_con + 3 * ci for ci in cis]] = -1.0
            g_rows.append(row)
            h_rows.append(-PLANTED_MIN_FN_N)
        for ci, (_, _, bilat) in enumerate(j_con_list):
            c0 = off_con + 3 * ci
            if not bilat:
                add_cone(c0, 3500.0)
            else:
                lb[c0 : c0 + 3] = -2500.0
                ub[c0 : c0 + 3] = 2500.0
        # A free bar only rests on the world while it presses into it: the plan may lift it off, never drive it in
        for bi, (jbw_red, basis) in enumerate(j_bw_list):
            lb[off_bw + 3 * bi : off_bw + 3 * bi + 3] = ub[off_bw + 3 * bi : off_bw + 3 * bi + 3] = 0.0
            row = np.zeros(n_var, dtype=np.float64)
            jn = basis[:, 0] @ jbw_red
            row[:n_red] = -(jn @ acc0)
            g_rows.append(row)
            h_rows.append(18.0 * float(jn @ qvel_red))
        for hi in range(n_hb):
            add_cone(off_hb + 3 * hi, 400.0)

        # The plan stays within the lifter's strength: unbounded, it pries against a pad or the bar with torques no joint has, which clipping then undoes
        t_mat = np.zeros((nb - 6, n_var), dtype=np.float64)
        t_mat[:, :n_red] = m_red[6:nb, :]
        for ci, (jc_red, basis, _) in enumerate(j_con_list):
            t_mat[:, off_con + 3 * ci : off_con + 3 * ci + 3] = -(jc_red[:, 6:nb].T @ basis)
        for hi, (jh_red, jb_red, basis) in enumerate(j_hb_list):
            t_mat[:, off_hb + 3 * hi : off_hb + 3 * hi + 3] = (jh_red - jb_red)[:, 6:nb].T @ basis
        for gi, (jg_red, _) in enumerate(grip_eqs):
            t_mat[:, off_grip + g_off[gi] : off_grip + g_off[gi + 1]] = -jg_red[:, 6:nb].T
        g_rows.extend([*t_mat, *-t_mat])
        h_rows.extend([*(w.body_act_limits - b_red[6:nb]), *(w.body_act_limits + b_red[6:nb])])

        h_mat = 0.5 * (h_mat + h_mat.T) + 1e-6 * np.eye(n_var)
        g_mat = np.vstack(g_rows) if g_rows else None
        h_vec = np.asarray(h_rows, dtype=np.float64) if g_rows else None

        sol = solve_qp(P=h_mat, q=g_vec, G=g_mat, h=h_vec, A=a_eq, b=b_eq, lb=lb, ub=ub, solver="daqp")
        if sol is None:
            tau_fb = b_red[6:nb] + 35.0 * (target.q_hinge_ref - q_cur) - 10.0 * qd_cur
            # The fallback plans no acceleration of its own; the form ranges still hold
            self._brace_form(tau_fb, target, m_red, np.zeros(n_red))
            return self.brace_torques()

        qdd_sol = sol[:n_red]
        f_con_sol = sol[off_con:off_bw]
        f_hb_sol = sol[off_hb:off_grip]
        f_grip_sol = sol[off_grip:off_slack]

        tau_act = m_red[6:nb, :] @ qdd_sol + b_red[6:nb]
        for ci, (jc_red, basis, _) in enumerate(j_con_list):
            tau_act -= jc_red[:, 6:nb].T @ (basis @ f_con_sol[3 * ci : 3 * ci + 3])
        for hi, (jh_red, jb_red, basis) in enumerate(j_hb_list):
            tau_act += (jh_red - jb_red)[:, 6:nb].T @ (basis @ f_hb_sol[3 * hi : 3 * hi + 3])
        for gi, (jg_red, _) in enumerate(grip_eqs):
            tau_act -= jg_red[:, 6:nb].T @ f_grip_sol[g_off[gi] : g_off[gi + 1]]

        # Overdamped proportional symmetry torque (MuJoCo implicit damping stabilizes velocity; zero explicit vel gain)
        if sym_pairs:
            for ql, qr, cl, cr, sgn in sym_pairs:
                err_q = float(data.qpos[ql]) - sgn * float(data.qpos[qr])
                tau_corr = 8.0 * err_q
                tau_act[cl - 6] -= tau_corr
                tau_act[cr - 6] += sgn * tau_corr

        self._brace_form(tau_act, target, m_red, qdd_sol)
        return self.brace_torques()

    @staticmethod
    def _held_inertia(m: np.ndarray, hd: np.ndarray) -> np.ndarray:
        """Inertia mapping a held force to the mean acceleration over CONTROL_STEPS implicit steps: N·H·(Σ Gʲ)⁻¹."""
        h = m + hd
        # Each step's damping takes the previous step's velocity gain off the next: qacc_j = (H⁻¹M)ʲ·H⁻¹·F
        g = np.linalg.solve(h, m)
        s, g_j = np.eye(len(m)), np.eye(len(m))
        for _ in range(CONTROL_STEPS - 1):
            g_j = g_j @ g
            s += g_j
        m_hold = CONTROL_STEPS * np.linalg.solve(s.T, h.T).T
        return 0.5 * (m_hold + m_hold.T)

    def _brace_form(self, tau_plan: np.ndarray, target: ControlTarget, m_red: np.ndarray, qdd_plan: np.ndarray) -> None:
        """Set the planned torques and the form brace that brace_torques adds to them, from the current state, until the next tick."""
        self._tau_plan, self._brace = tau_plan, None
        if target.form_bounds is None:
            return
        f_idx, f_lo, f_hi = target.form_bounds
        # The grip chain, the legs a body stands on, or a spine on a resting pelvis soaks up a joint's own-inertia torque: brace it at least in proportion to its strength
        standing = all(b.startswith(("calcn_", "toes_")) for b in target.support_bodies)
        planted = [b[-1] for b in target.support_bodies] if standing else []
        closed = self.arm_hinge[f_idx] | np.isin(self.leg_side[f_idx], planted) | (self.spine_hinge[f_idx] & ("pelvis" in target.support_bodies))
        # A joint's apparent inertia, the rest of the free body moving with it: its mass-matrix diagonal overstates it, overshooting coupled braces (hip against spine)
        w_ff = np.linalg.inv(m_red)[np.ix_(6 + f_idx, 6 + f_idx)]
        m_ii = 1.0 / np.diag(w_ff)
        m_eff = np.where(closed, np.maximum(m_ii, self.world.body_act_limits[f_idx] / FORM_BRACE_ACC), m_ii)
        self._brace = (f_idx, f_lo, f_hi, target.form_gain * m_eff, w_ff, qdd_plan[6 + f_idx])

    def brace_torques(self) -> np.ndarray:
        """The planned torques plus, for a joint leaving its form range within the horizon, the torque to stop it at the edge: re-evaluated every step."""
        tau = self._tau_plan.copy()
        if self._brace is not None:
            f_idx, f_lo, f_hi, gm, w_ff, a_plan = self._brace
            d, hz, h = self.world.data, FORM_HORIZON_S, self.world.model.opt.timestep
            qd = d.qvel[self.world.red_dof_adrs[6 + f_idx]]
            q_pred = d.qpos[self.hinge_qadrs[f_idx]] + hz * qd
            a_lo, a_hi = 2.0 * (f_lo - q_pred) / (hz * hz), 2.0 * (f_hi - q_pred) / (hz * hz)
            # Its damping acts on the velocity the step will reach (stable PD): the last step's acceleration, less the last braces, plus these braces
            qd_prev, tb_prev = self._brace_last or (qd, np.zeros_like(qd))
            c = gm * 2.0 * h / hz
            carry = c * ((qd - qd_prev) / h - w_ff @ tb_prev)
            g_lo, g_hi = gm * (a_lo - a_plan) - carry, gm * (a_hi - a_plan) - carry
            tb = np.zeros_like(qd)
            # Braced joints on one chain (wrist flexion and deviation) move each other: solved apart, each one's brace kicks the other every step
            if (on := (g_lo > 0.0) | (g_hi < 0.0)).any():
                k = c[on, None] * w_ff[np.ix_(on, on)]
                tb[on] = np.linalg.solve(np.eye(len(k)) + k, np.where(g_lo > 0.0, g_lo, g_hi)[on])
            self._brace_last = (qd, tb)
            tau[f_idx] += tb
        return np.clip(tau, -self.world.body_act_limits, self.world.body_act_limits)


def min_jerk(s: float) -> float:
    t = float(np.clip(s, 0.0, 1.0))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def min_jerk_rate(s: float) -> float:
    """Derivative of min_jerk with respect to s."""
    t = float(np.clip(s, 0.0, 1.0))
    return 30.0 * t * t * (1.0 - t) * (1.0 - t)


def initialize_sim_pose(
    world: SimWorld,
    qpos_human_init: np.ndarray,
    finger_styles: tuple[str, str] = ("bar", "bar"),
    drop_to_floor: bool = True,
    floor_bodies: tuple[str, ...] = ("calcn_l", "calcn_r", "toes_l", "toes_r"),
    floor_target_z: float = 0.0,
    bar_quat_r: list[float] | None = None,
) -> np.ndarray:
    """Initialize human & physical barbell cleanly on physical surfaces before mj_step."""
    q_sim = np.zeros(world.model.nq, dtype=np.float64)
    q_h = qpos_human_init.copy()
    world.myo.set_finger_grip(q_h, "l", finger_styles[0])
    world.myo.set_finger_grip(q_h, "r", finger_styles[1])
    world.myo.apply_couplings(q_h)

    if drop_to_floor:
        myo = world.myo
        d = mujoco.MjData(myo.model)
        d.qpos[:] = q_h
        mujoco.mj_kinematics(myo.model, d)
        bids = {myo.body_id(b) for b in floor_bodies}
        # Feet stand on their sole primitives, other segments on their skin
        drop = sole_drops(myo)
        soles, owners = sole_points(myo, d, drop)
        lows = [float(soles[np.isin(owners, list(bids)), 2].min())] if np.isin(owners, list(bids)).any() else []
        if (sel := myo.skin.vertex_mask(bids - {myo.body_id(b) for b in drop})).any():
            lows.append(float(myo.skin.vertices(d, sel)[:, 2].min()))
        # On the surface, inside the 1 mm contact margin: hovering at its edge, whether a support bears load on the first step is float noise
        q_h[2] -= min(lows) - floor_target_z

    q_sim[: world.myo.model.nq] = q_h
    if world.has_barbell:
        if not world.is_smith:
            if bar_quat_r is not None:
                r_bar_mj = render_to_mj_mat(Rotation.from_quat(bar_quat_r).as_matrix())
                q_xyzw = Rotation.from_matrix(r_bar_mj).as_quat()
                q_sim[world.bar_qpos_adr + 3 : world.bar_qpos_adr + 7] = q_xyzw[[3, 0, 1, 2]]
            else:
                q_sim[world.bar_qpos_adr + 3 : world.bar_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        world.data.qpos[:] = q_sim
        mujoco.mj_forward(world.model, world.data)
        if world.bar_mount_pairs:
            # The bar starts as oriented, each mount's bar point on its body site
            p_bar_mj = np.mean(
                [world.data.site_xpos[a] - (world.data.site_xpos[b] - world.data.xpos[world.bar_body_id]) for a, b in world.bar_mount_pairs],
                axis=0,
            )
        elif world.is_trap_bar or world.is_ez_bar or world.is_kettlebell or bar_quat_r is not None:
            p_bar_mj = np.mean(
                [world.data.site_xpos[a] - (world.data.site_xpos[b] - world.data.xpos[world.bar_body_id]) for a, b in world.hand_bar_site_pairs],
                axis=0,
            )
        else:
            p_bar_mj = 0.5 * (
                world.data.site_xpos[world.grip_site_ids["l"]] + world.data.site_xpos[world.grip_site_ids["r"]]
            )
        if world.is_smith:
            q_sim[world.bar_qpos_adr] = float(p_bar_mj[2]) - float(world.model.body_pos[world.bar_body_id, 2])
        else:
            q_sim[world.bar_qpos_adr : world.bar_qpos_adr + 3] = p_bar_mj

    if world.has_rolling_bars:
        world.data.qpos[:] = q_sim
        mujoco.mj_forward(world.model, world.data)
        for s, (bid, qadr, _) in world.rolling_bar_bodies.items():
            q_sim[qadr] = float(world.data.site_xpos[world.grip_site_ids[s], 0]) - float(world.model.body_pos[bid, 0])

    world.data.qpos[:] = q_sim
    world.data.qvel[:] = 0.0
    world.set_finger_targets(q_sim)
    mujoco.mj_forward(world.model, world.data)
    return q_sim
