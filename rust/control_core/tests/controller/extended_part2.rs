use super::*;
use crate::core_part2::*;
use crate::extended_part1::*;

#[test]
fn a_command_a_tick_late_takes_over_without_the_joint_braking_or_passing_its_target() {
    // The loop's 20 ms period slips against the receiver's 2.5 ms ticks, so now and then a command is
    // taken a tick later than the last. The tick between the old ramp's end and the late command keeps
    // the stream's velocity at the old target instead of braking the joint at zero velocity: right J5
    // and J4 stuttered every 0.7 s on it (2026-10-16). A command two ticks late still stops it.
    let (mut c, mut h) = deferred_ramp_fixture();
    let speed = 1.0;
    let mut driven = Vec::new();
    let mut target = 0.0;
    let (mut sequence, mut next) = (2, 0);
    for k in 0..8 * 6 + 1 {
        let now = tick_ms(k);
        c.tick(now, &mut h);
        driven.push((now, h.feedback[0].position, h.feedback[0].velocity, target));
        if k == next {
            target += speed * 0.020;
            let reply = move_deferred(&mut c, &mut h, now, sequence, target, speed);
            assert!(reply.accepted, "{:?}", reply.reason);
            sequence += 1;
            next += if sequence == 5 { 9 } else { 8 }; // The fourth command comes a tick late.
        }
    }
    for pair in driven[1..].windows(2) {
        let ((_, q0, _, _), (t1, q1, v1, goal)) = (pair[0], pair[1]);
        assert_eq!(v1, speed, "braked at {t1} ms: {driven:?}");
        assert!(
            q1 <= goal + 1e-12,
            "passed the target at {t1} ms: {q1} > {goal}"
        );
        assert!(
            q1 >= q0 - 1e-12 && q1 - q0 <= speed * 0.003 + 1e-12,
            "{t1} ms: {q0} -> {q1}"
        );
    }
}

#[test]
fn a_ramp_that_would_start_within_the_stopping_margin_is_refused() {
    let (mut c, mut h) = interpolated_fixture();
    // Ends 0.1 rad from the limit, but ramps from 2.98 (moving away at 2 rad/s over 40 ms).
    let reply = move_with(&mut c, &mut h, 2, 2, 2.9, -2.0, 0.0, 3.0);
    assert!(!reply.accepted);
    assert_eq!(reply.reason, Reason::CollisionViolation);
}

#[test]
fn a_stop_keeps_the_last_commands_feed_forward_holding_the_joint() {
    // A joint held out against gravity by 3 Nm of feed-forward: without it, stopping would drop
    // the load onto the position loop and sag the joint past its tracking bound.
    let (mut c, mut h) = interpolated_fixture();
    assert!(move_with(&mut c, &mut h, 2, 2, 0.0, 0.0, 3.0, 2.5).accepted);
    let reply = c.handle(
        3,
        Request::Stop {
            authority: auth(&c, 3),
        },
        &mut h,
    );
    assert!(reply.accepted, "{:?}", reply.reason);
    c.tick(4, &mut h);
    assert_eq!(c.status().state, State::Stopped);
    assert_eq!(c.status().joints[0].effort, 3.0);
}

#[test]
fn joint_limits_read_from_json_are_exactly_the_values_written() {
    // The live receiver reads its configuration from JSON, and the collision envelope carries the
    // same limits as binary floats. serde_json's default float parser can be 1 ULP off: it read
    // right J1's upper limit 1.6313617420196533 as ...531, and the receiver refused an envelope at
    // exactly its limits as a collision violation (2026-09-29).
    for text in [
        "1.6313617420196533",
        "-0.9554215860366821",
        "-0.8491166424751282",
    ] {
        let parsed: f64 = serde_json::from_str(text).unwrap();
        assert_eq!(parsed, text.parse::<f64>().unwrap(), "{text}");
    }
}

#[test]
fn a_joint_settling_past_a_command_at_the_edge_of_its_range_can_still_be_commanded() {
    // The command is at the edge of the usable range (0.1 rad from the limit, outside the
    // floor's 0.0775 stopping margin); the joint has settled 0.03 rad past it, inside that margin.
    let (mut c, mut h) = interpolated_fixture();
    assert!(move_with(&mut c, &mut h, 2, 2, 2.9, 0.0, 0.0, 3.0).accepted);
    h.feedback[0].position = 2.93;
    c.tick(3, &mut h);
    let reply = move_with(&mut c, &mut h, 4, 3, 2.9, 0.0, 0.0, 3.0);
    assert!(reply.accepted, "{:?}", reply.reason);
    // A command there is still refused.
    let reply = move_with(&mut c, &mut h, 5, 4, 2.95, 0.0, 0.0, 3.0);
    assert_eq!(reply.reason, Reason::CollisionViolation);
}

fn move_with_ramp(
    c: &mut Controller,
    h: &mut Loopback,
    now: u64,
    sequence: u64,
    ramp: Vec<f64>,
) -> Reply {
    let checked = envelope(c, h, now);
    let mut commanded = joints(2, 0.4, 1.0);
    for joint in commanded.iter_mut() {
        joint.effort = 1.0;
    }
    c.handle(
        now,
        Request::Move {
            collision: Some(checked),
            authority: auth(c, sequence),
            identity: identity(),
            ramp_efforts: ramp,
            joints: commanded,
        },
        h,
    )
}

#[test]
fn a_ramp_effort_accelerates_only_the_ramp_and_is_never_held() {
    // An acceleration's effort belongs to the ramp that changes the velocity: held after it, or
    // through a stop, it would push the joint on in that direction.
    let (mut c, mut h) = interpolated_fixture();
    assert!(move_with_ramp(&mut c, &mut h, 10, 2, vec![2.0, 0.0]).accepted);
    assert_eq!(c.status().joints[0].effort, 3.0); // Its own 1 Nm, and 2 accelerating it.
    assert_eq!(c.status().joints[1].effort, 1.0);
    c.tick(30, &mut h);
    assert_eq!(c.status().joints[0].effort, 3.0);
    c.tick(50, &mut h); // The ramp is over: only its own.
    assert_eq!(c.status().joints[0].effort, 1.0);
    // A stop in the middle of a ramp holds the joint with its own effort, not the ramp's.
    assert!(move_with_ramp(&mut c, &mut h, 60, 3, vec![2.0, 0.0]).accepted);
    assert!(
        c.handle(
            61,
            Request::Stop {
                authority: auth(&c, 4)
            },
            &mut h
        )
        .accepted
    );
    for now in 62..600 {
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().joints[0].effort, 1.0);
    // Refused: a ramp effort for some joints only, or over the effort limit with the command's own.
    let (mut c, mut h) = interpolated_fixture();
    let short = move_with_ramp(&mut c, &mut h, 10, 2, vec![2.0]);
    assert_eq!(short.reason, Reason::InvalidCommand);
    let over = move_with_ramp(&mut c, &mut h, 11, 3, vec![4.5, 0.0]); // 1 + 4.5 over the 5 Nm limit.
    assert_eq!(over.reason, Reason::InvalidCommand);
    let bad = move_with_ramp(&mut c, &mut h, 12, 4, vec![f64::NAN, 0.0]);
    assert_eq!(bad.reason, Reason::InvalidCommand);
}

#[test]
fn a_quiet_drive_among_answering_ones_holds_the_arm_until_it_answers() {
    // The left gripper stopped answering for over 30 ms with the left arm raised; cutting every
    // joint's torque dropped the arm (2026-09-30). Now the arm is held on the drives that answer,
    // the quiet one keeps its last command, and it is re-armed only once every drive answers.
    let (mut c, mut h) = armed(2);
    let mut raised = joints(2, 1.0, 0.0);
    raised[0].effort = 4.0;
    let r = Request::Move {
        collision: None,
        authority: auth(&c, 2),
        identity: identity(),
        ramp_efforts: Vec::new(),
        joints: raised,
    };
    assert!(c.handle(2, r, &mut h).accepted);
    c.tick(3, &mut h); // Both readings reach the command...
    h.quiet = vec![false, true]; // ...then the second drive stops answering.
    for now in 4..30 {
        c.tick(now, &mut h);
    }
    let status = c.status();
    assert!(matches!(status.state, State::Stopping | State::Stopped));
    assert_eq!(status.reason, Reason::FeedbackStale);
    assert!(h.enabled && status.lease.is_none());
    assert_eq!(status.joints[0].effort, 4.0); // Held against its load.
    assert_eq!(status.joints[1].position, 1.0); // The quiet one keeps its command.
                                                // While it is quiet the arm stays held: no re-arm.
    assert!(claim(&mut c, &mut h, 30).accepted);
    let refused = c.handle(
        31,
        Request::Arm {
            collision: None,
            authority: auth(&c, 1),
        },
        &mut h,
    );
    assert_eq!(refused.reason, Reason::FeedbackStale);
    assert!(h.enabled);
    // It answers again: re-armed where it is held.
    h.quiet = Vec::new();
    c.tick(32, &mut h);
    let reply = c.handle(
        33,
        Request::Arm {
            collision: None,
            authority: auth(&c, 2),
        },
        &mut h,
    );
    assert!(reply.accepted, "{:?}", reply.reason);
    assert_eq!(c.status().state, State::Holding);
    // Every drive quiet at once (the bus) still cuts torque.
    h.quiet = vec![true, true];
    for now in 34..60 {
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Faulted);
    assert!(!h.enabled);
}

#[test]
fn a_move_bound_to_a_fresh_offer_renews_the_lease_with_it() {
    // A teleop cycle makes two requests: an offer, then the move whose verdict binds it. The move renews the
    // lease as Renew would, so the cycle needs no separate offer and renewal.
    let (mut c, mut h) = collision_fixture();
    let checked = envelope(&mut c, &mut h, 1);
    let r = c.handle(
        1,
        Request::Arm {
            authority: auth(&c, 1),
            collision: Some(checked),
        },
        &mut h,
    );
    assert!(r.accepted);
    let first = r.status.lease.unwrap();
    assert_eq!(first.expires_at_ms, 101); // The arm's offer, issued at 1.
    let mut sequence = 2;
    for now in (30..=300).step_by(30) {
        let checked = envelope(&mut c, &mut h, now);
        let r = c.handle(
            now,
            Request::Move {
                authority: auth(&c, sequence),
                identity: identity(),
                ramp_efforts: Vec::new(),
                joints: joints(2, 0.0, 0.0),
                collision: Some(checked),
            },
            &mut h,
        );
        assert!(r.accepted, "{:?}", r.reason);
        assert_eq!(r.status.lease.as_ref().unwrap().expires_at_ms, now + 100);
        assert_eq!(r.status.command_expires_at_ms, Some(now + 100));
        sequence += 1;
        c.tick(now + 1, &mut h);
    }
    // Moves alone kept it 300 ms past the first lease, and the lease id rotated as with Renew.
    assert_eq!(c.status().state, State::Executing);
    let lease = c.status().lease.unwrap();
    assert_ne!(lease.id, first.id);
    let stale = Authority {
        epoch: c.status().epoch,
        session: lease.session.clone(),
        lease: first.id,
        sequence,
    };
    let checked = envelope(&mut c, &mut h, 305);
    let refused = c.handle(
        305,
        Request::Move {
            authority: stale,
            identity: identity(),
            ramp_efforts: Vec::new(),
            joints: joints(2, 0.0, 0.0),
            collision: Some(checked),
        },
        &mut h,
    );
    assert_eq!(refused.reason, Reason::WrongLease);
    // A move bound to an offer older than the lease's expiry is still accepted, but never shortens it.
    let older = offer(&mut c, &mut h, 306);
    let fresh = offer(&mut c, &mut h, 310);
    let r = c.handle(
        310,
        Request::Renew {
            authority: auth(&c, sequence + 1),
            offer: fresh,
        },
        &mut h,
    );
    assert!(r.accepted);
    let r = c.handle(
        311,
        Request::Move {
            authority: auth(&c, sequence + 2),
            identity: identity(),
            ramp_efforts: Vec::new(),
            joints: joints(2, 0.0, 0.0),
            collision: Some(robot_control::collision::MotionEnvelope {
                offer: older,
                world_revision: "fixed-world".into(),
                scope: "inter_branch".into(),
                lower: vec![-2.5; 2],
                upper: vec![2.5; 2],
            }),
        },
        &mut h,
    );
    assert!(r.accepted, "{:?}", r.reason);
    assert_eq!(r.status.lease.unwrap().expires_at_ms, 410);
}

fn motion_fixture() -> (Controller, Loopback) {
    let mut cfg = config(1);
    cfg.interpolation_ms = 20;
    cfg.collision = Some(robot_control::collision::CollisionPolicy {
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        max_verdict_ms: 80,
        reaction_ms: 10,
        bound: robot_control::collision::Bound::Motion,
    });
    let mut c = Controller::new(cfg, "boot-a".into()).unwrap();
    let mut h = Loopback::new(&[0.0]);
    assert!(claim(&mut c, &mut h, 0).accepted);
    (c, h)
}

fn boxed(
    c: &mut Controller,
    h: &mut Loopback,
    now: u64,
    low: f64,
    high: f64,
) -> robot_control::collision::MotionEnvelope {
    robot_control::collision::MotionEnvelope {
        offer: offer(c, h, now),
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        lower: vec![low],
        upper: vec![high],
    }
}

#[test]
fn a_motion_box_covers_the_reference_ramp_and_a_stop_from_the_speed_bound() {
    // Tracking bound 0.5, stop acceleration 2, limit reaction 30 ms (20 ms feedback, 10 reaction).
    let reserve = |speed: f64| 0.5 + speed * 0.03 + speed * speed / 4.0;
    let (mut c, mut h) = motion_fixture();
    // At rest a joint may move at its approach floor, 0.5 rad/s.
    let rest = reserve(0.5);
    let arm = |c: &mut Controller, h: &mut Loopback, now: u64, edge: f64, sequence: u64| {
        let collision = Some(boxed(c, h, now, -edge, edge));
        c.handle(
            now,
            Request::Arm {
                authority: auth(c, sequence),
                collision,
            },
            h,
        )
    };
    assert_eq!(
        arm(&mut c, &mut h, 1, rest - 0.01, 1).reason,
        Reason::CollisionViolation
    );
    assert!(arm(&mut c, &mut h, 2, rest + 0.001, 2).accepted);
    assert_eq!(c.status().speed_bounds, vec![[0.5, 0.5]]);
    // A move up at 1 rad/s ramps from 0 to 0.02: its box holds that ramp, the tracking bound and above
    // it a stop from 1.5 rad/s (a servo overshoots the speed it follows, and its readings are noisy);
    // below it, one from the floor.
    let fast = reserve(1.5);
    let mut sequence = 3;
    let mut moved = |c: &mut Controller, h: &mut Loopback, now: u64, low: f64, high: f64| {
        let collision = Some(boxed(c, h, now, low, high));
        let mut joints = joints(1, 0.02, 1.0);
        joints[0].kp = 10.0;
        sequence += 1;
        c.handle(
            now,
            Request::Move {
                authority: auth(c, sequence),
                identity: identity(),
                joints,
                collision,
                ramp_efforts: Vec::new(),
            },
            h,
        )
    };
    assert_eq!(
        moved(&mut c, &mut h, 3, -rest + 0.01, 0.02 + fast).reason,
        Reason::CollisionViolation
    );
    assert_eq!(
        moved(&mut c, &mut h, 4, -rest, 0.02 + fast - 0.01).reason,
        Reason::CollisionViolation
    );
    assert!(moved(&mut c, &mut h, 5, -rest - 0.001, 0.02 + fast + 0.001).accepted);
    assert_eq!(c.status().speed_bounds, vec![[0.5, 1.5]]);
    // The reference ramps on to 0.02 and rests there.
    assert_eq!(c.status().reference_ends, vec![0.02]);
    // Once the ramp ends the bound falls at the joint's stop acceleration, no faster.
    for now in 6..=75 {
        c.tick(now, &mut h);
    }
    let bound = c.status().speed_bounds[0][1];
    assert!(
        (1.5 - 2.0 * 0.051..=1.5 - 2.0 * 0.049).contains(&bound),
        "{bound}"
    );
    assert_eq!(c.status().state, State::Executing);
}

#[test]
fn under_a_motion_bound_a_run_of_readings_over_the_speed_bound_trips_but_one_does_not() {
    let (mut c, mut h) = motion_fixture();
    let collision = Some(boxed(&mut c, &mut h, 1, -2.9, 2.9));
    assert!(
        c.handle(
            1,
            Request::Arm {
                authority: auth(&c, 1),
                collision
            },
            &mut h
        )
        .accepted
    );
    h.feedback[0].velocity = 0.6; // Over the 0.5 rad/s bound at rest, well under the 2 rad/s cap...
    c.tick(2, &mut h);
    h.feedback[0].velocity = 0.0;
    c.tick(3, &mut h);
    assert_eq!(c.status().state, State::Holding);
    for now in 4..7 {
        h.feedback[0].velocity = 0.6; // ...then three samples in a row.
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().reason, Reason::LimitViolation);
    assert_eq!(c.status().state, State::Stopping);
    assert!(h.enabled);
    // Without a motion bound the same run is under the cap.
    let (mut c, mut h) = armed(1);
    for now in 2..6 {
        h.feedback[0].velocity = 0.6;
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Holding);
}

#[test]
fn under_a_motion_bound_a_joint_at_rest_keeps_its_rest_tracking_error() {
    let mut cfg = config(1);
    cfg.interpolation_ms = 20;
    cfg.joints[0].rest_tracking_error = Some(0.25); // Half its 0.5 bound.
    cfg.collision = Some(robot_control::collision::CollisionPolicy {
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        max_verdict_ms: 80,
        reaction_ms: 10,
        bound: robot_control::collision::Bound::Motion,
    });
    let joint = cfg.joints[0].clone();
    // Its share of the bound grows from its approach floor (0.5) to its cap (2.0).
    use robot_control::collision::tracking_bound;
    assert_eq!(tracking_bound(&joint, 0.5), 0.25);
    assert_eq!(tracking_bound(&joint, 1.25), 0.375);
    assert_eq!(tracking_bound(&joint, 2.5), 0.5);
    let mut c = Controller::new(cfg, "boot-a".into()).unwrap();
    let mut h = Loopback::new(&[0.0]);
    assert!(claim(&mut c, &mut h, 0).accepted);
    // At rest the box keeps the rest error and a stop from the floor: 0.25 + 0.015 + 0.0625.
    let rest = 0.25 + 0.5 * 0.03 + 0.25 / 4.0;
    let collision = Some(boxed(&mut c, &mut h, 1, -rest + 0.005, rest));
    let refused = c.handle(
        1,
        Request::Arm {
            authority: auth(&c, 1),
            collision,
        },
        &mut h,
    );
    assert_eq!(refused.reason, Reason::CollisionViolation);
    let collision = Some(boxed(&mut c, &mut h, 2, -rest - 0.001, rest + 0.001));
    assert!(
        c.handle(
            2,
            Request::Arm {
                authority: auth(&c, 2),
                collision
            },
            &mut h
        )
        .accepted
    );
    // Trailing its reference by 0.3 at rest trips it (within its whole 0.5 bound, but not at rest).
    h.feedback[0].position = 0.3;
    c.tick(3, &mut h);
    assert_eq!(c.status().reason, Reason::TrackingError);
    // Braked to a hold (at rest, at once), not dropped.
    assert!(matches!(c.status().state, State::Stopping | State::Stopped));
    assert!(h.enabled);
}

/// What a trip reports beside its reason: the joint, the check, the reading and the limit broken.
fn last_trip(c: &Controller) -> (Reason, String, String, f64, f64) {
    let trip = c
        .status()
        .last_trip
        .expect("a trip names its joint and check");
    (trip.reason, trip.joint, trip.check, trip.value, trip.limit)
}

#[test]
fn a_trip_names_the_joint_the_check_and_the_reading_against_its_limit() {
    // A drive over its temperature limit: the one limit a session's samples did not record.
    let (mut c, mut h) = armed(2);
    assert!(c.status().last_trip.is_none());
    h.feedback[1].temperature = 75.5;
    c.tick(2, &mut h);
    assert_eq!(c.status().reason, Reason::LimitViolation);
    assert_eq!(
        last_trip(&c),
        (
            Reason::LimitViolation,
            "axis-1".into(),
            "temperature".into(),
            75.5,
            70.0
        )
    );
    assert_eq!(c.status().last_trip.unwrap().at_ms, 2);

    // Far over the speed allowed: the reading against three times it.
    let (mut c, mut h) = armed(1);
    h.feedback[0].velocity = 6.5;
    c.tick(2, &mut h);
    assert_eq!(
        last_trip(&c),
        (
            Reason::LimitViolation,
            "axis-0".into(),
            "speed".into(),
            6.5,
            6.0
        )
    );

    // Over it for three readings in a row.
    let (mut c, mut h) = armed(1);
    for now in 2..5 {
        h.feedback[0].velocity = -2.5;
        c.tick(now, &mut h);
    }
    assert_eq!(
        last_trip(&c),
        (
            Reason::LimitViolation,
            "axis-0".into(),
            "sustained_speed".into(),
            2.5,
            2.0
        )
    );

    // Trailing its command past the tracking bound.
    let (mut c, mut h) = armed(1);
    h.feedback[0].position = 0.6;
    c.tick(2, &mut h);
    assert_eq!(c.status().reason, Reason::TrackingError);
    let (reason, joint, check, value, limit) = last_trip(&c);
    assert_eq!(
        (reason, joint.as_str(), check.as_str(), limit),
        (Reason::TrackingError, "axis-0", "tracking_error", 0.5)
    );
    assert!((value - 0.6).abs() < 1e-12);
}

#[test]
fn the_last_trip_stays_after_the_reading_recovers() {
    let (mut c, mut h) = armed(1);
    h.feedback[0].temperature = 71.0;
    c.tick(2, &mut h);
    h.feedback[0].temperature = 25.0;
    for now in 3..400 {
        c.tick(now, &mut h);
    }
    assert!(matches!(c.status().state, State::Stopped | State::Stopping));
    // The trip stays after the reading recovers, for the session's evidence.
    assert_eq!(last_trip(&c).2, "temperature");
}

#[test]
fn a_violation_while_the_arm_brakes_does_not_overwrite_what_stopped_it() {
    let (mut c, mut h) = armed(2);
    h.feedback[0].temperature = 71.0;
    c.tick(2, &mut h);
    assert!(matches!(c.status().state, State::Stopping | State::Stopped));
    // Another joint breaks a limit while stopped: the stop already made carries on.
    h.feedback[1].effort = 9.0;
    for now in 3..6 {
        c.tick(now, &mut h);
    }
    let trip = c.status().last_trip.unwrap();
    assert_eq!(
        (trip.joint.as_str(), trip.check.as_str(), trip.at_ms),
        ("axis-0", "temperature", 2)
    );
}

fn armed_with(cfg: Config) -> (Controller, Loopback) {
    let count = cfg.joints.len();
    let mut c = Controller::new(cfg, "boot-a".into()).unwrap();
    let mut h = Loopback::new(&vec![0.0; count]);
    assert!(claim(&mut c, &mut h, 0).accepted);
    let arm = Request::Arm {
        collision: None,
        authority: auth(&c, 1),
    };
    assert!(c.handle(1, arm, &mut h).accepted);
    (c, h)
}

/// Joint 1 reads 0.84 rad/s, then stops answering (live-20261015T234712Z: the right gripper, mid-move).
fn quiet_while_moving(c: &mut Controller, h: &mut Loopback) {
    let mut moving = joints(2, 0.5, 0.0);
    moving[1].velocity = 0.84;
    let r = Request::Move {
        collision: None,
        authority: auth(c, 2),
        identity: identity(),
        ramp_efforts: Vec::new(),
        joints: moving,
    };
    assert!(c.handle(2, r, h).accepted);
    c.tick(3, h);
    h.quiet = vec![false, true];
    for now in 4..60 {
        c.tick(now, h);
    }
}

#[test]
fn a_gripper_that_goes_quiet_is_set_aside_and_the_arm_re_armed_without_it() {
    // The right gripper stopped answering mid-move (2026-10-15). Its last reading, 0.84 rad/s, never
    // settled, so the receiver braked for 7 minutes, holding the arm up, and could not have re-armed it
    // to lower it. A quiet gripper is set aside: the stop completes, the arm is re-armed without it and
    // moved on the drives that answer, and the gripper keeps its last command.
    let mut cfg = config(2);
    cfg.joints[1].gripper = true;
    let (mut c, mut h) = armed_with(cfg);
    quiet_while_moving(&mut c, &mut h);
    let status = c.status();
    assert_eq!(status.state, State::Stopped);
    assert_eq!(status.reason, Reason::FeedbackStale);
    assert_eq!(status.set_aside, vec!["axis-1".to_string()]);
    assert!(h.enabled);
    assert!(claim(&mut c, &mut h, 60).accepted);
    let arm = Request::Arm {
        collision: None,
        authority: auth(&c, 1),
    };
    let reply = c.handle(61, arm, &mut h);
    assert!(reply.accepted, "{:?}", reply.reason);
    let mut lowered = joints(2, 0.0, 0.0);
    lowered[1].position = c.status().joints[1].position;
    let r = Request::Move {
        collision: None,
        authority: auth(&c, 2),
        identity: identity(),
        ramp_efforts: Vec::new(),
        joints: lowered,
    };
    assert!(c.handle(62, r, &mut h).accepted);
    for now in 63..90 {
        c.tick(now, &mut h);
    }
    let status = c.status();
    assert_eq!(status.state, State::Executing, "{:?}", status.reason);
    assert_eq!(
        (status.joints[0].position, status.joints[1].position),
        (0.0, 0.5)
    );
    // Disabling ends the session's set-aside: re-arming again needs every drive.
    let disable = Request::Disable {
        authority: auth(&c, 3),
    };
    assert!(c.handle(90, disable, &mut h).accepted);
    assert!(c.status().set_aside.is_empty());
}

#[test]
fn a_quiet_arm_joints_last_speed_does_not_keep_the_arm_braking() {
    // An arm joint is never set aside (the arm cannot be lowered without it), but its last reading no
    // longer keeps the receiver braking: the stop completes and holds the arm, re-arming is refused
    // until it answers, and the client can ask the operator to support the arm and disable it.
    let (mut c, mut h) = armed(2);
    quiet_while_moving(&mut c, &mut h);
    let status = c.status();
    assert_eq!(status.state, State::Stopped);
    assert!(status.set_aside.is_empty());
    assert!(claim(&mut c, &mut h, 60).accepted);
    let arm = Request::Arm {
        collision: None,
        authority: auth(&c, 1),
    };
    assert_eq!(c.handle(61, arm, &mut h).reason, Reason::FeedbackStale);
    assert!(h.enabled);
}
