# Frozen general control guidance, revision 1

This is human-authored generic control guidance, with no demonstration-derived
trajectories, task solutions or test-scene ground truth. It is not a released
SenseNova historical ICL package.

Read the instruction and identify each arm and object in the camera views.
Use small, reversible motions to determine how visible motion corresponds to
joint changes. Coordinate both arms without undoing completed stages. Inspect
the new observation after every action chunk, and adapt when the expected motion
or grasp does not occur. Avoid declaring completion based solely on appearance.

Joint arrays always use the provided runtime active-joint order. Do not guess a
fixed 24/36/52-dimensional robot layout. Mimic joints are handled by the native
runner. Return absolute targets, with at most the permitted change per 50ms tick.

When tactile images are present, their labels identify the sites and distance
normalization. Use them as additional local surface-proximity feedback. A change
in a TacMap is not a calibrated contact force or proof of a secure grasp. When
they are absent, rely on RGB and proprioception; never fabricate tactile data.
