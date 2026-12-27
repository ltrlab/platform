use super::*;
use crate::core_part2::*;

#[test]
fn stopping_equations_cover_both_directions_and_zero() {
    for velocity in [-2.0, 0.0, 2.0] {
        let stop = JointStop::new(0.5, velocity, 4.0).unwrap();
        let end = stop.sample(100.0, 1.0, 1.0);
        assert_eq!(end.velocity, 0.0);
        assert_eq!(end.position, 0.5 + velocity * velocity.abs() / 8.0);
        assert_eq!(stop.sample(0.0, 1.0, 1.0).velocity, velocity);
    }
    assert!(JointStop::new(0.0, 1.0, 0.0).is_none());
}

pub(crate) fn idle_request(c: &Controller, sequence: u64) -> Request {
    Request::Idle {
        authority: auth(c, sequence),
    }
}

pub(crate) fn disable_request(c: &Controller, sequence: u64) -> Request {
    Request::Disable {
        authority: auth(c, sequence),
    }
}

#[test]
fn idle_is_zero_gain_backdrive_that_follows_the_measured_pose() {
    let (mut c, mut h) = fixture(2);
    assert!(claim(&mut c, &mut h, 0).accepted);
    h.feedback[0].position = 0.4;
    let reply = c.handle(1, idle_request(&c, 1), &mut h);
    assert!(reply.accepted);
    assert_eq!(reply.status.state, State::Idle);
    assert!(h.enabled);
    assert_eq!(h.enables, 1);
    assert_eq!(reply.status.joints[0].position, 0.4);
    assert!(reply
        .status
        .joints
        .iter()
        .all(|j| j.kp == 0.0 && j.kd == 0.0 && j.velocity == 0.0 && j.effort == 0.0));
    // Backdriving far beyond the tracking bound is not a fault with zero gains.
    h.feedback[1].position = -1.2;
    c.tick(2, &mut h);
    let status = c.status();
    assert_eq!(status.state, State::Idle);
    assert_eq!(status.joints[1].position, -1.2);
    assert_eq!(status.joints[1].kp, 0.0);
}

#[test]
fn enable_from_idle_holds_measured_pose_without_a_second_enable() {
    let (mut c, mut h) = fixture(1);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(c.handle(1, idle_request(&c, 1), &mut h).accepted);
    h.feedback[0].position = 0.25;
    c.tick(2, &mut h);
    let reply = c.handle(
        3,
        Request::Arm {
            collision: None,
            authority: auth(&c, 2),
        },
        &mut h,
    );
    assert!(reply.accepted);
    assert_eq!(reply.status.state, State::Holding);
    assert_eq!(h.enables, 1);
    assert_eq!(reply.status.joints[0].position, 0.25);
    assert_eq!(reply.status.joints[0].kp, 10.0);
}

#[test]
fn enable_from_idle_is_refused_while_backdriven() {
    let (mut c, mut h) = fixture(1);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(c.handle(1, idle_request(&c, 1), &mut h).accepted);
    // Backdriven: every new sample reads fast (Idle's zero-gain apply resets the loopback).
    for now in 2..5 {
        h.feedback[0].velocity = 0.5;
        c.tick(now, &mut h);
    }
    h.feedback[0].velocity = 0.5;
    let reply = c.handle(
        5,
        Request::Arm {
            collision: None,
            authority: auth(&c, 2),
        },
        &mut h,
    );
    assert_eq!(reply.reason, Reason::InvalidState);
    assert_eq!(c.status().state, State::Idle);
    assert!(h.enabled);
}

#[test]
fn one_fast_reading_while_idle_is_drive_noise_not_a_backdriven_arm() {
    let (mut c, mut h) = fixture(1);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(c.handle(1, idle_request(&c, 1), &mut h).accepted);
    h.feedback[0].velocity = 0.5;
    c.tick(2, &mut h);
    h.feedback[0].velocity = 0.0;
    c.tick(3, &mut h);
    h.feedback[0].velocity = 0.5;
    c.tick(4, &mut h);
    let reply = c.handle(
        5,
        Request::Arm {
            collision: None,
            authority: auth(&c, 2),
        },
        &mut h,
    );
    assert!(reply.accepted, "{:?}", reply.reason);
    assert_eq!(c.status().state, State::Holding);
}

#[test]
fn move_requires_enable_after_idle() {
    let (mut c, mut h) = fixture(1);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(c.handle(1, idle_request(&c, 1), &mut h).accepted);
    let reply = c.handle(2, move_request(&c, 2, 1, 0.1, 0.0), &mut h);
    assert_eq!(reply.reason, Reason::InvalidState);
    assert_eq!(c.status().state, State::Idle);
}

#[test]
fn idle_owner_loss_disables_instead_of_holding() {
    let (mut c, mut h) = fixture(1);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(c.handle(1, idle_request(&c, 1), &mut h).accepted);
    c.tick(99, &mut h);
    assert_eq!(c.status().state, State::Idle);
    c.tick(100, &mut h);
    let status = c.status();
    assert_eq!(status.state, State::Disarmed);
    assert_eq!(status.reason, Reason::LeaseExpired);
    assert!(status.lease.is_none());
    assert!(!h.enabled);
    let writes = h.writes;
    c.tick(150, &mut h);
    assert_eq!(h.writes, writes);
}

#[test]
fn idle_must_be_refreshed_like_any_command() {
    let (mut c, mut h) = fixture(1);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(c.handle(1, idle_request(&c, 1), &mut h).accepted);
    let next = offer(&mut c, &mut h, 50);
    assert!(
        c.handle(
            50,
            Request::Renew {
                authority: auth(&c, 2),
                offer: next
            },
            &mut h
        )
        .accepted
    );
    c.tick(100, &mut h);
    assert_eq!(c.status().state, State::Disarmed);
    assert_eq!(c.status().reason, Reason::CommandExpired);
    assert!(!h.enabled);
}

#[test]
fn deferred_idle_refresh_cannot_accelerate_periodic_writes() {
    let (mut c, mut h) = fixture(1);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(c.handle_deferred(1, idle_request(&c, 1), &mut h).accepted);
    let writes = h.writes;
    assert_eq!(writes, 1);
    for sequence in 2..6 {
        assert!(
            c.handle_deferred(2, idle_request(&c, sequence), &mut h)
                .accepted
        );
    }
    assert_eq!(h.writes, writes);
    c.tick(3, &mut h);
    assert_eq!(h.writes, writes + 1);
}

#[test]
fn idle_from_hold_drops_gains_now_and_clears_collision_bounds() {
    let (mut c, mut h) = collision_fixture();
    let checked = envelope(&mut c, &mut h, 1);
    assert!(
        c.handle(
            1,
            Request::Arm {
                authority: auth(&c, 1),
                collision: Some(checked)
            },
            &mut h
        )
        .accepted
    );
    let writes = h.writes;
    let reply = c.handle_deferred(2, idle_request(&c, 2), &mut h);
    assert!(reply.accepted);
    assert_eq!(reply.status.state, State::Idle);
    assert!(reply.status.collision_expires_at_ms.is_none());
    assert!(reply
        .status
        .joints
        .iter()
        .all(|j| j.kp == 0.0 && j.kd == 0.0));
    assert_eq!(h.writes, writes + 1);
    assert_eq!(h.enables, 1);
    // Hand motion outside the former collision box is not a collision fault.
    h.feedback[0].position = 2.8;
    c.tick(3, &mut h);
    assert_eq!(c.status().state, State::Idle);
}

#[test]
fn disable_removes_torque_immediately_and_releases_ownership() {
    for moving in [false, true] {
        let (mut c, mut h) = armed(2);
        let mut sequence = 2;
        if moving {
            assert!(
                c.handle(2, move_request(&c, sequence, 2, 0.2, 0.0), &mut h)
                    .accepted
            );
            sequence += 1;
            assert_eq!(c.status().state, State::Executing);
        }
        let reply = c.handle(3, disable_request(&c, sequence), &mut h);
        assert!(reply.accepted);
        assert_eq!(reply.status.state, State::Disarmed);
        assert!(reply.status.lease.is_none());
        assert!(reply.status.command_expires_at_ms.is_none());
        assert!(reply
            .status
            .joints
            .iter()
            .all(|j| j.kp == 0.0 && j.kd == 0.0));
        assert!(!h.enabled);
        let writes = h.writes;
        c.tick(4, &mut h);
        assert_eq!(h.writes, writes);
        // A new owner must explicitly start again; nothing re-arms by itself.
        assert!(claim(&mut c, &mut h, 5).accepted);
        assert!(!h.enabled);
        assert_eq!(c.status().state, State::Disarmed);
    }
}

#[test]
fn idle_and_disable_never_clear_a_fault() {
    let (mut c, mut h) = armed(1);
    assert!(c.handle(2, Request::EmergencyStop, &mut h).accepted);
    assert!(claim(&mut c, &mut h, 3).accepted);
    assert_eq!(
        c.handle(4, idle_request(&c, 1), &mut h).reason,
        Reason::InvalidState
    );
    assert!(!h.enabled);
    let reply = c.handle(5, disable_request(&c, 2), &mut h);
    assert!(reply.accepted);
    assert_eq!(reply.status.state, State::Faulted);
    assert_eq!(reply.status.reason, Reason::EmergencyStop);
    assert!(reply.status.lease.is_none());
    assert!(!h.enabled);
}

#[test]
fn idle_and_disable_require_the_current_owner() {
    let (mut c, mut h) = fixture(1);
    assert!(claim(&mut c, &mut h, 0).accepted);
    let mut stale = auth(&c, 1);
    stale.session = "someone-else".into();
    let reply = c.handle(
        1,
        Request::Idle {
            authority: stale.clone(),
        },
        &mut h,
    );
    assert_eq!(reply.reason, Reason::WrongOwner);
    assert!(!h.enabled);
    assert_eq!(
        c.handle(2, Request::Disable { authority: stale }, &mut h)
            .reason,
        Reason::WrongOwner
    );
    assert!(c.status().lease.is_some());
}

pub(crate) fn with_gripper(mut cfg: Config) -> Config {
    let last = cfg.joints.len() - 1;
    cfg.joints[last].gripper = true;
    cfg
}

#[test]
fn gripper_config_field_defaults_to_an_ordinary_joint() {
    let text = r#"{"name":"a","unit":"radians","lower":-1,"upper":1,"max_velocity":1,"max_effort":1,
        "max_kp":1,"max_kd":1,"stop_acceleration":1,"hold_kp":1,"hold_kd":1,"max_tracking_error":1,
        "max_temperature":70}"#;
    let joint: JointLimits = serde_json::from_str(text).unwrap();
    assert!(!joint.gripper);
}

#[test]
fn a_gripper_needs_no_stopping_reserve_at_its_ends() {
    let mut cfg = with_gripper(config(2));
    cfg.collision = Some(robot_control::collision::CollisionPolicy {
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        max_verdict_ms: 40,
        reaction_ms: 10,
        bound: Default::default(),
    });
    for (gripper_low, accepted) in [(0.0, true), (0.01, false)] {
        let mut c = Controller::new(cfg.clone(), "boot-a".into()).unwrap();
        let mut h = Loopback::new(&[0.0, 0.0]);
        assert!(claim(&mut c, &mut h, 0).accepted);
        let mut checked = envelope(&mut c, &mut h, 1);
        // The gripper's box may start exactly at its position; it must still contain it.
        checked.lower[1] = gripper_low;
        let reply = c.handle(
            1,
            Request::Arm {
                authority: auth(&c, 1),
                collision: Some(checked),
            },
            &mut h,
        );
        assert_eq!(reply.accepted, accepted);
    }
}

#[test]
fn a_stopped_gripper_keeps_its_last_target_while_the_arm_brakes() {
    let mut c = Controller::new(with_gripper(config(2)), "boot-a".into()).unwrap();
    let mut h = Loopback::new(&[0.0, 0.0]);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(
        c.handle(
            1,
            Request::Arm {
                collision: None,
                authority: auth(&c, 1)
            },
            &mut h
        )
        .accepted
    );
    let r = move_request(&c, 2, 2, 0.1, 0.2);
    assert!(c.handle(2, r, &mut h).accepted);
    c.tick(100, &mut h);
    assert_eq!(c.status().state, State::Stopping);
    c.tick(150, &mut h);
    let joints = c.status().joints;
    assert!((joints[0].velocity - 0.1).abs() < 1e-10); // Braking at 2 rad/s^2.
    assert_eq!((joints[1].position, joints[1].velocity), (0.1, 0.0)); // Holding its target.
    c.tick(200, &mut h);
    c.tick(201, &mut h);
    assert_eq!(c.status().state, State::Stopped);
    assert_eq!(c.status().joints[1].position, 0.1);
}

#[test]
fn a_gripper_stalled_on_an_object_does_not_fault_but_an_arm_joint_does() {
    for gripper_stalled in [true, false] {
        let mut c = Controller::new(with_gripper(config(2)), "boot-a".into()).unwrap();
        let mut h = Loopback::new(&[0.0, 0.0]);
        assert!(claim(&mut c, &mut h, 0).accepted);
        assert!(
            c.handle(
                1,
                Request::Arm {
                    collision: None,
                    authority: auth(&c, 1)
                },
                &mut h
            )
            .accepted
        );
        let r = move_request(&c, 2, 2, 1.0, 0.0);
        assert!(c.handle(2, r, &mut h).accepted);
        // The jaws (or an arm joint) stop short of the target, 1 rad behind.
        let stalled = if gripper_stalled { 1 } else { 0 };
        h.feedback[stalled].position = 0.0;
        c.tick(3, &mut h);
        let status = c.status();
        if gripper_stalled {
            assert_eq!(status.state, State::Executing);
        } else {
            // Braked to a hold (at once: it was not moving), not dropped.
            assert_eq!(
                (status.state, status.reason),
                (State::Stopped, Reason::TrackingError)
            );
            assert!(h.enabled);
        }
    }
}

// Braking curves: in the fixture's collision policy a joint (limits +-3, cap 2 rad/s,
// 2 rad/s^2) may approach a limit only as fast as it can still stop at it, reacting within
// the feedback timeout and reaction allowance (30 ms), down to 0.5 rad/s, whose stopping
// margin (0.0775 rad) is all it keeps at each end.

pub(crate) fn arm_at(position: f64, upper: f64) -> (Controller, Loopback, Reply) {
    let (mut c, mut h) = collision_fixture();
    h.feedback[0].position = position;
    c.tick(1, &mut h);
    let mut checked = envelope(&mut c, &mut h, 1);
    checked.upper[0] = upper;
    let reply = c.handle(
        1,
        Request::Arm {
            authority: auth(&c, 1),
            collision: Some(checked),
        },
        &mut h,
    );
    (c, h, reply)
}

#[test]
fn limit_speed_is_the_cap_in_open_travel_and_stops_the_joint_at_the_limit() {
    use robot_control::collision::{limit_reserve, limit_speed, APPROACH_FLOOR_RAD_S};
    let mut cfg = config(1);
    let policy = robot_control::collision::CollisionPolicy {
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        max_verdict_ms: 40,
        reaction_ms: 10,
        bound: Default::default(),
    };
    cfg.collision = Some(policy.clone());
    let joint = &cfg.joints[0];
    assert_eq!(limit_speed(&policy, &cfg, joint, 3.0), 2.0);
    // One radian from the limit: under the cap, and it stops exactly at the limit.
    let v = limit_speed(&policy, &cfg, joint, 1.0);
    assert!(v > APPROACH_FLOOR_RAD_S && v < 2.0, "{v}");
    assert!((limit_reserve(&policy, &cfg, joint, 1.0) - 1.0).abs() < 1e-9);
    // Within the floor's stopping margin the reserve is that margin: more than the distance.
    assert_eq!(
        limit_speed(&policy, &cfg, joint, 0.05),
        APPROACH_FLOOR_RAD_S
    );
    assert!((limit_reserve(&policy, &cfg, joint, 0.05) - 0.0775).abs() < 1e-9);
    let mut gripper = joint.clone();
    gripper.gripper = true;
    assert_eq!(limit_speed(&policy, &cfg, &gripper, 0.01), 2.0);
    assert_eq!(limit_reserve(&policy, &cfg, &gripper, 0.01), 0.0);
}

#[test]
fn a_joint_near_its_limit_arms_with_a_box_reaching_the_limit() {
    let (c, h, reply) = arm_at(2.0, 3.0);
    assert!(reply.accepted, "{:?}", reply.reason);
    assert_eq!(c.status().state, State::Holding);
    assert!(h.enabled);
    // A box stopping short of the limit lacks the reserve.
    let (_, h, reply) = arm_at(2.0, 2.9);
    assert!(!reply.accepted);
    assert_eq!(reply.reason, Reason::CollisionViolation);
    assert!(!h.enabled);
}

#[test]
fn a_joint_uses_its_travel_up_to_the_floors_stopping_margin() {
    let (_, h, reply) = arm_at(2.95, 3.0); // 0.05 rad from the limit; the margin is 0.0775.
    assert!(!reply.accepted);
    assert_eq!(reply.reason, Reason::CollisionViolation);
    assert!(!h.enabled);
    let (_, _, reply) = arm_at(2.9, 3.0); // 0.1 rad: on the curve, which stops it at the limit.
    assert!(reply.accepted, "{:?}", reply.reason);
}

#[test]
fn approaching_a_limit_faster_than_the_curve_allows_trips_but_leaving_it_does_not() {
    // 0.6 rad from the upper limit a joint may approach it at about 1.49 rad/s.
    let (mut c, mut h, reply) = arm_at(2.4, 3.0);
    assert!(reply.accepted, "{:?}", reply.reason);
    for now in 2..5 {
        h.feedback[0].velocity = -1.8; // Away from it, within the 2 rad/s cap.
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Holding);
    for now in 5..8 {
        h.feedback[0].velocity = 1.8; // Toward it, three readings in a row.
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().reason, Reason::LimitViolation);
    assert_eq!(c.status().state, State::Stopping);
    assert!(h.enabled);
    // It is braked to rest short of the floor's stopping margin (0.0775 rad), where targets are
    // accepted again, and inside the box.
    for now in 8..3000 {
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Stopped);
    let held = c.status().joints[0].position;
    assert!(held <= 3.0 - 0.0775 + 1e-9, "{held}");
    assert!(held > 2.4);
}

pub(crate) fn interpolated_fixture() -> (Controller, Loopback) {
    let mut cfg = config(2);
    cfg.interpolation_ms = 40;
    cfg.collision = Some(robot_control::collision::CollisionPolicy {
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        max_verdict_ms: 100, // Longer than a ramp, so the verdict stays fresh through these tests.
        reaction_ms: 10,
        bound: Default::default(),
    });
    let mut c = Controller::new(cfg, "boot-a".into()).unwrap();
    let mut h = Loopback::new(&[0.0, 0.0]);
    assert!(claim(&mut c, &mut h, 0).accepted);
    let checked = envelope(&mut c, &mut h, 1);
    assert!(
        c.handle(
            1,
            Request::Arm {
                authority: auth(&c, 1),
                collision: Some(checked),
            },
            &mut h,
        )
        .accepted
    );
    (c, h)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn move_with(
    c: &mut Controller,
    h: &mut Loopback,
    now: u64,
    sequence: u64,
    q: f64,
    v: f64,
    effort: f64,
    upper: f64,
) -> Reply {
    let mut checked = envelope(c, h, now);
    checked.upper = vec![upper; 2];
    let mut commanded = joints(2, q, v);
    for joint in commanded.iter_mut() {
        joint.effort = effort;
    }
    c.handle(
        now,
        Request::Move {
            collision: Some(checked),
            authority: auth(c, sequence),
            identity: identity(),
            ramp_efforts: Vec::new(),
            joints: commanded,
        },
        h,
    )
}

#[test]
fn velocity_and_effort_feed_forward_are_accepted_with_a_collision_box() {
    let (mut c, mut h) = interpolated_fixture();
    let reply = move_with(&mut c, &mut h, 2, 2, 0.2, 1.0, 1.5, 2.5);
    assert!(reply.accepted, "{:?}", reply.reason);
    let status = c.status();
    assert_eq!(status.state, State::Executing);
    assert_eq!(
        (status.joints[0].velocity, status.joints[0].effort),
        (1.0, 1.5)
    );
}

#[test]
fn a_move_ramps_from_where_the_stream_came_from_then_holds() {
    let (mut c, mut h) = interpolated_fixture();
    // 0.4 rad at 1 rad/s over the 40 ms period: the reference starts at 0.36.
    assert!(move_with(&mut c, &mut h, 10, 2, 0.4, 1.0, 0.0, 2.5).accepted);
    assert!((c.status().joints[0].position - 0.36).abs() < 1e-9);
    c.tick(30, &mut h);
    let halfway = c.status().joints[0];
    assert!((halfway.position - 0.38).abs() < 1e-9 && halfway.velocity == 1.0);
    // The ramp has run: the first tick after it holds the target with the stream's velocity (for a next
    // command a tick late), and the next holds it at zero velocity.
    c.tick(50, &mut h);
    let there = c.status().joints[0];
    assert!((there.position - 0.4).abs() < 1e-9 && there.velocity == 1.0);
    c.tick(52, &mut h);
    let held = c.status().joints[0];
    assert!((held.position - 0.4).abs() < 1e-9 && held.velocity == 0.0);
}

/// The live receiver's timing: requests are taken between ticks (`handle_deferred`) and first
/// driven at the next tick; ticks come every 2.5 ms on a whole-millisecond clock.
pub(crate) fn deferred_ramp_fixture() -> (Controller, Loopback) {
    let mut cfg = config(2);
    cfg.interpolation_ms = 20;
    cfg.collision = Some(robot_control::collision::CollisionPolicy {
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        max_verdict_ms: 100,
        reaction_ms: 10,
        bound: Default::default(),
    });
    let mut c = Controller::new(cfg, "boot-a".into()).unwrap();
    let mut h = Loopback::new(&[0.0, 0.0]);
    assert!(claim(&mut c, &mut h, 0).accepted);
    let checked = envelope(&mut c, &mut h, 1);
    let arm = Request::Arm {
        authority: auth(&c, 1),
        collision: Some(checked),
    };
    assert!(c.handle(1, arm, &mut h).accepted);
    (c, h)
}

pub(crate) fn move_deferred(
    c: &mut Controller,
    h: &mut Loopback,
    now: u64,
    sequence: u64,
    q: f64,
    v: f64,
) -> Reply {
    let offer = c.handle_deferred(now, Request::Offer, h).offer.unwrap().id;
    let checked = robot_control::collision::MotionEnvelope {
        offer,
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        lower: vec![-2.5; 2],
        upper: vec![2.5; 2],
    };
    let request = Request::Move {
        collision: Some(checked),
        authority: auth(c, sequence),
        identity: identity(),
        ramp_efforts: Vec::new(),
        joints: joints(2, q, v),
    };
    c.handle_deferred(now, request, h)
}

pub(crate) fn tick_ms(k: u64) -> u64 {
    10 + k * 5 / 2 // 10, 12, 15, 17, 20, ...: every 2.5 ms on a whole-millisecond clock.
}

#[test]
fn a_stream_of_deferred_moves_keeps_its_velocity_through_every_handover() {
    // A loop moving a joint at 1 rad/s sends a target every 20 ms (the ramp period), each taken just
    // after a tick. Every tick that drives the stream must carry its velocity: a ramp timed from the
    // request's acceptance ended a tick before the next command was driven, and that tick held the
    // joint at zero velocity, so damping braked it every command period (50 Hz judder, 2026-10-16).
    let (mut c, mut h) = deferred_ramp_fixture();
    let speed = 1.0;
    let mut driven = Vec::new();
    for k in 0..8 * 6 {
        let now = tick_ms(k);
        c.tick(now, &mut h);
        driven.push((now, h.feedback[0].position, h.feedback[0].velocity));
        if k % 8 == 0 {
            let target = speed * 0.020 * (k / 8 + 1) as f64;
            let reply = move_deferred(&mut c, &mut h, now, k / 8 + 2, target, speed);
            assert!(reply.accepted, "{:?}", reply.reason);
        }
    }
    // From the first tick that drives the stream on, every tick moves at its speed, along one line.
    for pair in driven[1..].windows(2) {
        let ((t0, q0, _), (t1, q1, v1)) = (pair[0], pair[1]);
        assert_eq!(v1, speed, "zero-velocity tick at {t1} ms: {driven:?}");
        let expected = speed * (t1 - t0) as f64 / 1000.0;
        assert!(
            (q1 - q0 - expected).abs() < 1e-9,
            "{t0}->{t1}: {q0} -> {q1}"
        );
    }
}

#[test]
fn a_deferred_move_that_is_not_followed_stops_at_its_target_once_its_ramp_has_run() {
    // Without a next command, the joint arrives at the target one ramp after the first tick that
    // drove it. The tick after the ramp keeps the stream's velocity there (a next command could be a
    // tick late); from the one after, it holds there at zero velocity.
    let (mut c, mut h) = deferred_ramp_fixture();
    c.tick(tick_ms(0), &mut h);
    assert!(move_deferred(&mut c, &mut h, tick_ms(0), 2, 0.02, 1.0).accepted);
    for k in 1..=8 {
        c.tick(tick_ms(k), &mut h); // Ticks at 12..30 ms: the ramp, from 12 ms, runs to 32 ms.
        assert_eq!(h.feedback[0].velocity, 1.0, "at {} ms", tick_ms(k));
    }
    c.tick(tick_ms(9), &mut h); // 32 ms: the ramp has run; its velocity is kept at the target.
    assert_eq!(h.feedback[0].velocity, 1.0);
    assert!((h.feedback[0].position - 0.02).abs() < 1e-12);
    c.tick(tick_ms(10), &mut h); // 35 ms: held.
    assert_eq!(h.feedback[0].velocity, 0.0);
    assert!((h.feedback[0].position - 0.02).abs() < 1e-12);
    c.tick(tick_ms(20), &mut h);
    assert_eq!(
        (h.feedback[0].position, h.feedback[0].velocity),
        (0.02, 0.0)
    );
}
