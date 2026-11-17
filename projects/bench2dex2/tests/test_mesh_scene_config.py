"""Prevent scene inputs/phases and off-screen landmarks leaking into fitting."""
from pathlib import Path
import json,sys,tempfile,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mesh_scene_config import load_scene,scene_path,contact_phase,selected_frames,keypoint_observation_masks


class MeshSceneConfigTests(unittest.TestCase):
 def test_new_scene_does_not_inherit_side_inputs_or_contacts(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'scene.json';path.write_text(json.dumps({'path_base':'config','output_root':'oblique'}))
   scene=load_scene(path)
   self.assertEqual(scene['contact_phases'],[])
   self.assertIsNone(scene.get('video'))
   self.assertIsNone(scene.get('tracker'))
   self.assertIsNone(scene['validation_frame_range'])
   self.assertEqual(scene_path(scene,'contact_targets'),Path(directory)/'oblique/contact_targets.npz')
   with self.assertRaises(ValueError):scene_path(scene,'tracker')

 def test_contact_phases_are_inclusive_and_video_specific(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'scene.json';path.write_text(json.dumps({'contact_phases':[
    {'hand':'left','body':'base','start_frame':85,'end_frame':309},
    {'hand':'right','body':'tray','start_frame':95,'end_frame':309}]}))
   scene=load_scene(path)
   self.assertIsNone(contact_phase(scene,94,1))
   self.assertEqual(contact_phase(scene,95,1)['body'],'tray')
   self.assertEqual(contact_phase(scene,309,1)['body'],'tray')
   self.assertIsNone(contact_phase(scene,310,1))
   self.assertIsNone(contact_phase(scene,315,1))

 def test_sampling_uses_supplied_source_indices(self):
  np.testing.assert_array_equal(selected_frames([80,84,90,107,300],start=84,end=300,stride=2),[84,107])
  with self.assertRaises(ValueError):selected_frames([80,84,90],frames=[150])

 def test_outside_and_ambiguous_keypoints_cannot_be_observations(self):
  obs=np.full((2,2,21,2),50.)
  obs[0,0,0]=[-54,90]  # oblique wrist can be inferred outside the image
  obs[0,0,1]=[960,50]
  obs[0,0,2]=[50,540]
  obs[0,0,3]=[50,-1]
  obs[0,0,4]=[np.nan,50]
  in_frame,used=keypoint_observation_masks(obs,[960,540],[False,True],[[True,True],[True,True]])
  self.assertFalse(in_frame[0,0,:5].any())
  self.assertTrue(used[0,0,5:].all())
  self.assertTrue(in_frame[1].all())
  self.assertFalse(used[1].any())
  _,invalid_hand=keypoint_observation_masks(obs,[960,540],hand_valid=[[False,True],[True,True]])
  self.assertFalse(invalid_hand[0,0].any())


if __name__=='__main__':unittest.main()
