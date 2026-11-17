"""Run with .venv-retarget-mj4/bin/python -m unittest discover -s tests -p test_contact_dynamics.py."""
import hashlib
import importlib.util
from pathlib import Path
import unittest

try:
    import mink
    import mujoco
except ImportError as exc:
    raise unittest.SkipTest('Contact dynamics tests require .venv-retarget-mj4') from exc
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('phone_contact', ROOT / 'scripts/phone_stand_contact.py')
contact = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contact)


class ContactDynamicsTests(unittest.TestCase):
    def test_frozen_hand_unchanged(self):
        p = ROOT / 'runs/phone_stand_task_v1/snapshot/hands.npz'
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), '8e4b898970b4fc40daf1db322d7a787bcd0de9510d36304b6669583508647f4b')

    def test_shared_passive_object_and_bounded_robot(self):
        for filename, free in [('fixed.xml', False), ('free.xml', True)]:
            m = mujoco.MjModel.from_xml_path(str(contact.OUT / filename))
            contract = contact.model_contract(m)
            self.assertEqual(contract['object_actuators'], [])
            self.assertEqual(m.nu, 56)
            self.assertEqual(m.nq, 65 if free else 58)
            self.assertEqual(m.neq, 0)
            self.assertTrue(np.all(m.jnt_limited[m.actuator_trnid[:, 0]]))
            self.assertTrue(np.all(m.actuator_forcerange[:, 1] > 0))

    def test_gravity_coordinate_roundtrip(self):
        ref = contact.read_reference()
        hands = np.load(contact.SNAP / 'hands.npz')['joints_camera_m']
        T = ref['camera_T_sim']
        camera = np.einsum('nij,nhkj->nhki', T[:, :3, :3], ref['joints']) + T[:, None, None, :3, 3]
        np.testing.assert_allclose(camera, hands, atol=1e-7)
        np.testing.assert_allclose(ref['S'][:3, :3].T @ ref['S'][:3, :3], np.eye(3), atol=1e-12)

    def test_ik_clearance_is_a_displacement_bound(self):
        # A sphere begins 1mm above a floor. Request a target below the floor.
        # Dividing clearance by dt in a delta-q QP would allow it to tunnel.
        m = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom name="floor" type="plane" size="1 1 .1"/>
          <body><joint name="x" type="slide" axis="1 0 0" range="-1 1"/>
          <inertial mass=".1" pos="0 0 0" diaginertia=".01 .01 .01"/>
          <body pos="0 0 .011"><joint name="z" type="slide" axis="0 0 1" range="-1 1"/>
          <geom name="ball" size=".01"/><site name="tip"/></body></body>
          </worldbody></mujoco>''')
        c = mink.Configuration(m)
        task = mink.FrameTask('tip', 'site', 1, 0)
        task.set_target(mink.SE3.from_translation(np.array([0, 0, -.03])))
        limit = contact.make_displacement_collision_limit(mink, m, [(['floor'], ['ball'])])
        self.assertEqual(len(limit.geom_id_pairs), 1)
        for _ in range(30):
            velocity = mink.solve_ik(c, [task], .005, 'daqp', limits=[limit])
            c.integrate_inplace(velocity, .005)
        clearance = mujoco.mj_geomDistance(m, c.data, m.geom('floor').id, m.geom('ball').id, .1, None)
        self.assertGreaterEqual(clearance, .0003 - 1e-7)

    def test_robot_control_cannot_drive_object_without_contacts(self):
        m = mujoco.MjModel.from_xml_path(str(contact.OUT / 'fixed.xml'))
        for g in range(m.ngeom):
            if (m.geom(g).name or '').startswith('collision_hand_'):
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
        a, b = mujoco.MjData(m), mujoco.MjData(m)
        reference = np.load(contact.OUT / 'ik_reference.npz')['qpos'][120]
        a.qpos[:] = b.qpos[:] = reference
        qa, _ = contact.joints_for_actuators(m)
        a.ctrl[:] = a.qpos[qa]
        b.ctrl[:] = b.qpos[qa] + .1
        obj = [m.joint(n).qposadr[0] for n in ['lower_hinge', 'upper_hinge']]
        for _ in range(120):
            mujoco.mj_step(m, a)
            mujoco.mj_step(m, b)
        np.testing.assert_allclose(a.qpos[obj], b.qpos[obj], atol=1e-12)
        np.testing.assert_array_equal(a.qfrc_applied, 0)
        np.testing.assert_array_equal(b.xfrc_applied, 0)


if __name__ == '__main__':
    unittest.main()
