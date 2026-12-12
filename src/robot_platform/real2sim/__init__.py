"""From the real workcell to the simulated one (docs/simulation/REAL2SIM.md).

The stages, in the order the live run follows (docs/operator/LIVE_POLICY_RUN.md#the-order):

- measure: the workcell file's placeholders filled from the bench (`measure`), the table's place from the arm's own
  fingertip (`touchoff`), and a phone scan as a third, independent check (`scan_check`);
- capture: a phone's raw capture (`capture`, Stray Scanner) placed on the table's tags (`register`), written as a
  scene the splat trainer reads (scripts/splat/train_head_scene.py), or, in a room without the tags, kept unplaced in
  the phone's own upright world;
- render: the trained splat, cleaned of the robot and of anything over the table (`splat`), drawn behind MuJoCo's
  robot, cube and box in every camera (`backdrop`), its colours fitted to the real cameras (`color`), and checked
  against the phone's own pictures it did not train on (`views`);
- replay: the real demonstrations' commands played open-loop in the simulator (`replay`): does it do what the robot
  did?
- rank: does the simulator order policies as the robot does (`rank`)?

A scan is a camera's view of the room, not a measurement of what the robot touches: the table, box and cube stay
measured primitives. Nothing here moves the robot or talks to it.
"""
