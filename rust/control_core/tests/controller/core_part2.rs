use super::*;

#[test]
fn position_only_does_not_disable_receiver_owned_braking_from_measured_motion() {
    let (mut c, mut h) = direct_armed_with_policy(10, true);
    let id = offer(&mut c, &mut h, 2);
    let mut request = direct_request(&c, 2, id, 0.01, 0.0);
    if let Request::DirectUpdate { joints, .. } = &mut request {
        joints[0].effort = 1.2;
    }
    assert!(c.handle(3, request, &mut h).accepted);
    h.feedback[0].velocity = 0.2;
    let reply = c.handle_deferred(
        4,
        Request::Stop {
            authority: auth(&c, 3),
        },
        &mut h,
    );
    assert!(reply.accepted);
    assert_eq!(reply.status.reason, Reason::RequestedStop);
    assert_eq!(reply.status.state, State::Stopping);
    assert!(reply.status.lease.is_none());
    c.tick(5, &mut h);
    let command = c.status().joints[0];
    assert!(command.position > 0.01);
    assert!(command.velocity > 0.0 && command.velocity < 0.2);
    assert_eq!(command.effort, 1.2);
}

#[test]
fn direct_updates_chain_one_rpc_and_keep_receiver_issued_deadlines() {
    let (mut c, mut h) = direct_armed();
    let mut id = offer(&mut c, &mut h, 2);
    for n in 1..100 {
        let now = 2 + n * 10;
        let request = direct_request(&c, n + 1, id, 0.0, 0.0);
        let reply = c.handle(now, request, &mut h);
        assert!(reply.accepted, "{:?}", reply.reason);
        assert_eq!(reply.status.command_expires_at_ms, Some(now + 20));
        assert!(
            reply.status.lease.unwrap().expires_at_ms < reply.offer.as_ref().unwrap().expires_at_ms
        );
        id = reply.offer.unwrap().id;
    }
}

#[test]
fn direct_replay_invalid_batch_and_delayed_offer_cannot_change_targets_or_deadlines() {
    let (mut c, mut h) = direct_armed();
    let id = offer(&mut c, &mut h, 2);
    let request = direct_request(&c, 2, id, 0.01, 0.0);
    let accepted = c.handle(3, request.clone(), &mut h);
    assert!(accepted.accepted);
    assert!(!c.handle(4, request, &mut h).accepted);
    assert!(
        !c.handle(5, direct_request(&c, 3, id, 0.0, 0.0), &mut h)
            .accepted
    );
    let next = accepted.offer.unwrap().id;
    assert_eq!(
        c.handle(6, direct_request(&c, 3, next, 4.0, 0.0), &mut h)
            .reason,
        Reason::InvalidCommand
    );
    assert_eq!(c.status().command_expires_at_ms, Some(32));
    assert_eq!(c.status().lease.unwrap().last_sequence, 2);
    assert!(
        c.handle(7, direct_request(&c, 3, next, 0.01, 0.0), &mut h)
            .accepted
    );
    // Fresh lease renewal must not extend the old direct target.
    let fresh = offer(&mut c, &mut h, 20);
    assert!(
        c.handle(
            20,
            Request::Renew {
                authority: auth(&c, 4),
                offer: fresh
            },
            &mut h
        )
        .accepted
    );
    assert_eq!(c.status().command_expires_at_ms, Some(33));
    c.tick(33, &mut h);
    assert_eq!(c.status().reason, Reason::CommandExpired);

    let (mut c, mut h) = direct_armed();
    let old = offer(&mut c, &mut h, 2);
    assert_eq!(
        c.handle(32, direct_request(&c, 2, old, 0.0, 0.0), &mut h)
            .reason,
        Reason::OfferExpired
    );
    assert_eq!(c.status().lease.unwrap().last_sequence, 1);
}

#[test]
fn direct_velocity_expires_without_another_request_and_plain_move_is_rejected() {
    let (mut c, mut h) = direct_armed();
    let id = offer(&mut c, &mut h, 2);
    assert!(
        c.handle(3, direct_request(&c, 2, id, 0.01, 0.1), &mut h)
            .accepted
    );
    assert_eq!(c.status().joints[0].velocity, 0.1);
    c.tick(13, &mut h);
    assert_eq!(c.status().joints[0].velocity, 0.0);
    let mut request = move_request(&c, 3, 2, 0.01, 0.0);
    if let Request::Move { identity, .. } = &mut request {
        *identity = c.status().identity;
    }
    assert_eq!(c.handle(14, request, &mut h).reason, Reason::InvalidCommand);
    assert!(c.handle(15, Request::EmergencyStop, &mut h).accepted);
    assert!(c.status().lease.is_none());
}

#[test]
fn direct_mode_cannot_bypass_collision_policy_or_joint_limit_margin() {
    let (mut c, mut h) = armed(2);
    let id = offer(&mut c, &mut h, 2);
    assert_eq!(
        c.handle(3, direct_request(&c, 2, id, 0.0, 0.0), &mut h)
            .reason,
        Reason::InvalidCommand
    );
    let (mut c, mut h) = direct_armed();
    let id = offer(&mut c, &mut h, 2);
    assert_eq!(
        c.handle(3, direct_request(&c, 2, id, 2.99, 0.0), &mut h)
            .reason,
        Reason::InvalidCommand
    );
    assert_eq!(c.status().lease.unwrap().last_sequence, 1);
}

#[test]
fn direct_deferred_writes_keep_feedforward_across_a_period_and_report_application() {
    let (mut c, mut h) = direct_armed_with_timeout(15);
    let id = offer(&mut c, &mut h, 2);
    let before = h.writes;
    let first = c.handle_deferred(3, direct_request(&c, 2, id, 0.01, 0.1), &mut h);
    assert!(first.accepted && first.status.last_applied_target.is_none());
    assert_eq!(h.writes, before);
    c.tick(5, &mut h);
    assert_eq!(c.status().last_applied_target.unwrap().applied_at_ms, 5);
    c.tick(13, &mut h); // Service writes before accepting the next 100 Hz update.
    assert_eq!(c.status().joints[0].velocity, 0.1);
    let next = c.handle_deferred(
        13,
        direct_request(&c, 3, first.offer.unwrap().id, 0.02, 0.1),
        &mut h,
    );
    assert!(next.accepted);
    assert_eq!(next.status.last_applied_target.unwrap().sequence, 2);
    c.tick(15, &mut h);
    let applied = c.status().last_applied_target.unwrap();
    assert_eq!(
        (
            applied.sequence,
            applied.accepted_at_ms,
            applied.applied_at_ms
        ),
        (3, 13, 15)
    );
    c.tick(28, &mut h);
    assert_eq!(c.status().joints[0].velocity, 0.0);
}

#[test]
fn direct_shortened_source_window_and_feedback_timeout_survive_transport_stalls() {
    let (mut c, mut h) = direct_armed();
    let id = offer(&mut c, &mut h, 2);
    let mut request = direct_request(&c, 2, id, 0.0, 0.0);
    if let Request::DirectUpdate { valid_for_ms, .. } = &mut request {
        *valid_for_ms = 7;
    }
    assert_eq!(c.handle(9, request, &mut h).reason, Reason::OfferExpired);
    assert_eq!(c.status().lease.unwrap().last_sequence, 1);
    let id = offer(&mut c, &mut h, 10);
    assert!(
        c.handle(10, direct_request(&c, 2, id, 0.0, 0.0), &mut h)
            .accepted
    );
    h.frozen = true;
    c.tick(31, &mut h);
    assert_eq!(c.status().reason, Reason::FeedbackStale);
    assert!(!h.enabled);
}

pub(crate) fn envelope(
    c: &mut Controller,
    h: &mut Loopback,
    now: u64,
) -> robot_control::collision::MotionEnvelope {
    robot_control::collision::MotionEnvelope {
        offer: offer(c, h, now),
        world_revision: "fixed-world".into(),
        scope: "inter_branch".into(),
        lower: vec![-2.5; 2],
        upper: vec![2.5; 2],
    }
}

#[test]
fn collision_policy_requires_a_verdict_before_arm_or_move() {
    let (mut c, mut h) = collision_fixture();
    assert_eq!(
        c.handle(
            1,
            Request::Arm {
                authority: auth(&c, 1),
                collision: None
            },
            &mut h
        )
        .reason,
        Reason::CollisionRequired
    );
    assert!(!h.enabled);
    let checked = envelope(&mut c, &mut h, 2);
    assert!(
        c.handle(
            2,
            Request::Arm {
                authority: auth(&c, 1),
                collision: Some(checked)
            },
            &mut h
        )
        .accepted
    );
    let writes = h.writes;
    assert_eq!(
        c.handle_deferred(3, move_request(&c, 2, 2, 0.1, 0.), &mut h)
            .reason,
        Reason::CollisionRequired
    );
    assert_eq!(h.writes, writes);
    assert_eq!(c.status().joints[0].position, 0.);
}

#[test]
fn collision_expiry_survives_lease_renewal_and_stops_without_client_messages() {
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
    let checked = envelope(&mut c, &mut h, 2);
    assert!(
        c.handle(
            2,
            Request::Move {
                authority: auth(&c, 2),
                identity: identity(),
                ramp_efforts: Vec::new(),
                joints: joints(2, 0.1, 0.0),
                collision: Some(checked)
            },
            &mut h
        )
        .accepted
    );
    let renewal = offer(&mut c, &mut h, 20);
    assert!(
        c.handle(
            20,
            Request::Renew {
                authority: auth(&c, 3),
                offer: renewal
            },
            &mut h
        )
        .accepted
    );
    assert_eq!(c.status().collision_expires_at_ms, Some(42));
    // Position-only setpoints still require braking from measured velocity.
    for sample in &mut h.feedback {
        sample.velocity = 0.2;
    }
    c.tick(42, &mut h);
    assert_eq!(c.status().reason, Reason::CollisionExpired);
    assert_eq!(c.status().state, State::Stopping);
    assert!(c.status().lease.is_none());
    for now in 43..160 {
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Stopped);
    assert!((c.status().joints[0].position - 0.11).abs() < 1e-10);
    // Pushed out of the box while held, the joint is held (pulled back), not dropped.
    h.feedback[0].position = 2.6;
    c.tick(160, &mut h);
    assert_eq!(c.status().state, State::Stopped);
    assert!(h.enabled);
    assert!((c.status().joints[0].position - 0.11).abs() < 1e-10);
}

#[test]
fn collision_offer_cannot_be_delayed_reused_or_given_a_new_lifetime() {
    let (mut c, mut h) = collision_fixture();
    let late = envelope(&mut c, &mut h, 0);
    assert_eq!(
        c.handle(
            40,
            Request::Arm {
                authority: auth(&c, 1),
                collision: Some(late)
            },
            &mut h
        )
        .reason,
        Reason::CollisionExpired
    );
    let checked = envelope(&mut c, &mut h, 41);
    assert!(
        c.handle(
            41,
            Request::Arm {
                authority: auth(&c, 1),
                collision: Some(checked.clone())
            },
            &mut h
        )
        .accepted
    );
    assert_eq!(
        c.handle_deferred(
            42,
            Request::Move {
                authority: auth(&c, 2),
                identity: identity(),
                ramp_efforts: Vec::new(),
                joints: joints(2, 0.1, 0.),
                collision: Some(checked)
            },
            &mut h
        )
        .reason,
        Reason::InvalidOffer
    );
    assert_eq!(c.status().collision_expires_at_ms, Some(81));
}

#[test]
fn collision_envelopes_validate_scope_world_dimensions_finiteness_and_stopping_reserve() {
    for failure in 0..7 {
        let (mut c, mut h) = collision_fixture();
        let mut checked = envelope(&mut c, &mut h, 1);
        match failure {
            0 => checked.world_revision = "other-world".into(),
            1 => checked.scope = "all".into(),
            2 => {
                checked.upper.pop();
            }
            3 => checked.lower[0] = f64::NAN,
            4 => checked.lower[0] = -0.1, // contains current pose but lacks stopping reserve
            5 => checked.upper[1] = 0.1,
            _ => checked.upper[0] = 4., // outside operational limits
        }
        let result = c.handle(
            1,
            Request::Arm {
                authority: auth(&c, 1),
                collision: Some(checked),
            },
            &mut h,
        );
        assert!(!result.accepted);
        assert!(!h.enabled);
        assert_eq!(h.writes, 0);
    }
}

#[test]
fn deferred_requests_do_not_accelerate_periodic_writes_or_defer_emergency_stop() {
    let (mut c, mut h) = armed(1);
    let before = h.writes;
    let request = move_request(&c, 2, 1, 0.1, 0.0);
    assert!(c.handle_deferred(2, request, &mut h).accepted);
    for now in 3..10 {
        assert!(c.handle_deferred(now, Request::Status, &mut h).accepted);
    }
    assert_eq!(h.writes, before);
    assert_eq!(h.feedback[0].position, 0.0);
    c.tick(10, &mut h);
    assert_eq!(h.writes, before + 1);
    assert_eq!(h.feedback[0].position, 0.1);
    c.handle_deferred(11, Request::EmergencyStop, &mut h);
    assert!(!h.enabled);
    assert_eq!(h.writes, before + 1);
}

#[test]
fn acquire_never_enables_and_owner_is_exclusive() {
    let (mut c, mut h) = fixture(3);
    assert!(claim(&mut c, &mut h, 0).accepted);
    assert!(!h.enabled);
    assert_eq!(claim(&mut c, &mut h, 1).reason, Reason::Busy);
    assert_eq!(c.status().state, State::Disarmed);
}

#[test]
fn delayed_offer_and_acquire_cannot_start_new_window() {
    let (mut c, mut h) = fixture(1);
    let id = offer(&mut c, &mut h, 0);
    let request = Request::Acquire {
        epoch: "boot-a".into(),
        offer: id,
        session: "client".into(),
        group: "arbitrary-group".into(),
        identity: identity(),
    };
    assert_eq!(c.handle(100, request, &mut h).reason, Reason::OfferExpired);
    assert!(!h.enabled);
    assert!(c.status().lease.is_none());
}

#[test]
fn permit_expiry_is_issuance_time_not_arrival_time() {
    let (mut c, mut h) = fixture(1);
    let id = offer(&mut c, &mut h, 0);
    let r = c.handle(
        80,
        Request::Acquire {
            epoch: "boot-a".into(),
            offer: id,
            session: "client-a".into(),
            group: "arbitrary-group".into(),
            identity: identity(),
        },
        &mut h,
    );
    assert!(r.accepted);
    assert_eq!(r.status.lease.unwrap().expires_at_ms, 100);
    c.handle(
        81,
        Request::Arm {
            collision: None,
            authority: auth(&c, 1),
        },
        &mut h,
    );
    let queued = move_request(&c, 2, 1, 0.1, 0.0);
    assert!(!c.handle(100, queued, &mut h).accepted);
    assert_eq!(c.status().reason, Reason::LeaseExpired);
}

#[test]
fn rejects_duplicates_reordering_wrong_owner_and_previous_boot() {
    let (mut c, mut h) = armed(2);
    let request = move_request(&c, 4, 2, 0.1, 0.0);
    assert!(c.handle(2, request.clone(), &mut h).accepted);
    assert_eq!(c.handle(3, request, &mut h).reason, Reason::Sequence);
    let old = move_request(&c, 3, 2, 0.2, 0.0);
    assert_eq!(c.handle(4, old, &mut h).reason, Reason::Sequence);
    let mut wrong = auth(&c, 5);
    wrong.session = "client-b".into();
    assert_eq!(
        c.handle(
            5,
            Request::Arm {
                collision: None,
                authority: wrong.clone()
            },
            &mut h
        )
        .reason,
        Reason::WrongOwner
    );
    wrong.epoch = "previous-boot".into();
    assert_eq!(
        c.handle(
            6,
            Request::Arm {
                authority: wrong,
                collision: None
            },
            &mut h
        )
        .reason,
        Reason::WrongEpoch
    );
    assert_eq!(c.status().joints[0].position, 0.1);
}

#[test]
fn entire_batch_and_identity_are_validated_before_mutation() {
    let (mut c, mut h) = armed(2);
    let before = c.status().joints;
    for bad in [f64::NAN, f64::INFINITY, 4.0] {
        let mut values = joints(2, 0.1, 0.0);
        values[1].position = bad;
        let r = c.handle(
            2,
            Request::Move {
                collision: None,
                authority: auth(&c, 2),
                identity: identity(),
                ramp_efforts: Vec::new(),
                joints: values,
            },
            &mut h,
        );
        assert_eq!(r.reason, Reason::InvalidCommand);
        assert_eq!(c.status().joints, before);
        assert_eq!(h.feedback[0].position, 0.0);
    }
    let bad_length = move_request(&c, 2, 1, 0.1, 0.0);
    assert_eq!(
        c.handle(2, bad_length, &mut h).reason,
        Reason::InvalidCommand
    );
    let mut changed = identity();
    changed.calibration = "other".into();
    let r = c.handle(
        2,
        Request::Move {
            collision: None,
            authority: auth(&c, 2),
            identity: changed,
            joints: joints(2, 0.1, 0.0),
            ramp_efforts: Vec::new(),
        },
        &mut h,
    );
    assert_eq!(r.reason, Reason::WrongIdentity);
    assert_eq!(c.status().lease.unwrap().last_sequence, 1);
}

#[test]
fn rejected_motion_does_not_renew_deadline() {
    let (mut c, mut h) = armed(1);
    let r = move_request(&c, 2, 1, 10.0, 0.0);
    assert!(!c.handle(90, r, &mut h).accepted);
    c.tick(100, &mut h);
    assert_eq!(c.status().reason, Reason::LeaseExpired);
    assert!(c.status().lease.is_none());
}

#[test]
fn renewal_does_not_extend_old_motion_and_invalidates_old_permit() {
    let (mut c, mut h) = armed(1);
    let old_command = move_request(&c, 3, 1, 0.1, 0.0);
    let id = offer(&mut c, &mut h, 50);
    let r = c.handle(
        60,
        Request::Renew {
            authority: auth(&c, 2),
            offer: id,
        },
        &mut h,
    );
    assert!(r.accepted);
    assert_eq!(r.status.lease.unwrap().expires_at_ms, 150);
    assert_eq!(r.status.command_expires_at_ms, Some(100));
    assert_eq!(c.handle(70, old_command, &mut h).reason, Reason::WrongLease);
    c.tick(100, &mut h);
    assert_eq!(c.status().reason, Reason::CommandExpired);
    assert!(c.status().lease.is_none());
}

#[test]
fn new_motion_after_renewal_gets_only_new_offer_deadline() {
    let (mut c, mut h) = armed(1);
    let id = offer(&mut c, &mut h, 50);
    c.handle(
        55,
        Request::Renew {
            authority: auth(&c, 2),
            offer: id,
        },
        &mut h,
    );
    let r = move_request(&c, 3, 1, 0.1, 0.0);
    assert!(c.handle(60, r, &mut h).accepted);
    c.tick(110, &mut h);
    assert_eq!(c.status().state, State::Executing);
    c.tick(150, &mut h);
    assert_eq!(c.status().reason, Reason::LeaseExpired);
}

#[test]
fn expiry_stops_locally_and_the_owner_re_arms_where_the_stop_holds() {
    let (mut c, mut h) = armed(2);
    let r = move_request(&c, 2, 2, 0.1, 0.2);
    assert!(c.handle(2, r, &mut h).accepted);
    c.tick(100, &mut h);
    assert_eq!(c.status().state, State::Stopping);
    c.tick(150, &mut h);
    assert!((c.status().joints[0].velocity - 0.1).abs() < 1e-10);
    c.tick(200, &mut h);
    c.tick(201, &mut h);
    assert_eq!(c.status().state, State::Stopped);
    assert!((c.status().joints[0].position - 0.11).abs() < 1e-10);
    // A new owner re-arms it where the stop holds it: no new enable (the permit is single-use),
    // no limp moment; then it may move it again.
    assert!(claim(&mut c, &mut h, 202).accepted);
    let reply = c.handle(
        203,
        Request::Arm {
            collision: None,
            authority: auth(&c, 1),
        },
        &mut h,
    );
    assert!(reply.accepted, "{:?}", reply.reason);
    assert_eq!(c.status().state, State::Holding);
    assert!((c.status().joints[0].position - 0.11).abs() < 1e-10);
    assert!(h.enabled);
    assert_eq!(h.enables, 1);
    let r = move_request(&c, 2, 2, 0.0, 0.0);
    assert!(c.handle(204, r, &mut h).accepted);
    // Reset still disarms a stopped arm; Arm then enables it from Disarmed.
    let (mut c, mut h) = armed(2);
    let r = move_request(&c, 2, 2, 0.1, 0.2);
    assert!(c.handle(2, r, &mut h).accepted);
    for now in [100, 150, 200, 201] {
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Stopped);
    assert!(claim(&mut c, &mut h, 202).accepted);
    assert!(
        c.handle(
            204,
            Request::Reset {
                authority: auth(&c, 1)
            },
            &mut h
        )
        .accepted
    );
    assert!(!h.enabled);
    assert_eq!(c.status().state, State::Disarmed);
    assert!(
        c.handle(
            205,
            Request::Arm {
                collision: None,
                authority: auth(&c, 2)
            },
            &mut h
        )
        .accepted
    );
}

#[test]
fn emergency_stop_bypasses_ownership_and_never_auto_resumes() {
    let (mut c, mut h) = armed(1);
    let queued = move_request(&c, 2, 1, 0.1, 0.0);
    assert!(c.handle(2, Request::EmergencyStop, &mut h).accepted);
    assert!(!h.enabled);
    assert_eq!(c.status().state, State::Faulted);
    assert!(!c.handle(3, queued, &mut h).accepted);
    c.tick(200, &mut h);
    assert_eq!(c.status().state, State::Faulted);
    assert!(!h.enabled);
}

#[test]
fn frozen_feedback_and_hardware_failures_revoke_authority() {
    for kind in 0..4 {
        let (mut c, mut h) = armed(1);
        match kind {
            0 => h.frozen = true,
            1 => h.fail_read = true,
            2 => h.fail_write = true,
            _ => h.motor_fault = true,
        }
        c.tick(21, &mut h);
        assert_eq!(c.status().state, State::Faulted, "fault kind {kind}");
        assert_eq!(
            c.status().reason,
            if kind == 0 {
                Reason::FeedbackStale
            } else {
                Reason::HardwareFault
            }
        );
        assert!(c.status().lease.is_none());
        assert!(!h.enabled);
    }
}

#[test]
fn one_overspeed_reading_is_drive_noise_but_a_run_of_them_trips_to_a_hold() {
    let (mut c, mut h) = armed(1);
    h.feedback[0].velocity = 2.5; // Over the 2.0 rad/s cap once...
    c.tick(2, &mut h);
    h.feedback[0].velocity = 0.0;
    c.tick(3, &mut h);
    assert_eq!(c.status().state, State::Holding);
    for now in 4..7 {
        h.feedback[0].velocity = 2.5; // ...then three samples in a row.
        c.tick(now, &mut h);
    }
    // Braked to a hold, not dropped: torque stays on and authority is revoked, as for a stop.
    assert_eq!(c.status().reason, Reason::LimitViolation);
    assert_eq!(c.status().state, State::Stopping);
    assert!(c.status().lease.is_none());
    assert!(h.enabled);
}

#[test]
fn a_reading_far_over_the_speed_cap_trips_at_once() {
    let (mut c, mut h) = armed(1);
    h.feedback[0].velocity = 6.5; // Over three times the 2.0 rad/s cap.
    c.tick(2, &mut h);
    assert_eq!(c.status().reason, Reason::LimitViolation);
    assert_eq!(c.status().state, State::Stopping);
    assert!(h.enabled);
}

#[test]
fn a_trip_holds_a_raised_joint_with_its_feed_forward_and_its_owner_lowers_it() {
    // Right J2, 2026-09-29: raised near horizontal with 19 Nm of gravity fed forward, a run of
    // readings over its speed near a limit cut its torque and it fell. Now it is braked to a
    // hold that keeps the feed-forward; a new owner re-arms it there and moves it down.
    let (mut c, mut h) = armed(1);
    let mut raised = joints(1, 1.5, 0.0);
    raised[0].effort = 4.0; // Within the fixture's 5.0 limit.
    let r = Request::Move {
        collision: None,
        authority: auth(&c, 2),
        identity: identity(),
        ramp_efforts: Vec::new(),
        joints: raised,
    };
    assert!(c.handle(2, r, &mut h).accepted);
    for now in 3..6 {
        h.feedback[0].velocity = 2.5;
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Stopping);
    assert!(h.enabled);
    for now in 6..2000 {
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Stopped);
    let held = c.status().joints[0];
    assert!(h.enabled);
    assert_eq!(held.effort, 4.0);
    assert_eq!((held.kp, held.kd), (10.0, 1.0));
    assert!(claim(&mut c, &mut h, 2000).accepted);
    let reply = c.handle(
        2001,
        Request::Arm {
            collision: None,
            authority: auth(&c, 1),
        },
        &mut h,
    );
    assert!(reply.accepted, "{:?}", reply.reason);
    assert_eq!(c.status().joints[0], held);
    let r = move_request(&c, 2, 1, held.position - 0.01, 0.0);
    assert!(c.handle(2002, r, &mut h).accepted);
    assert_eq!(c.status().state, State::Executing);
}

#[test]
fn lost_feedback_or_a_drive_fault_still_cuts_torque() {
    let (mut c, mut h) = armed(1);
    h.motor_fault = true;
    c.tick(2, &mut h);
    assert_eq!(c.status().state, State::Faulted);
    assert!(!h.enabled);
}

#[test]
fn braking_starts_from_at_most_the_speed_cap() {
    // Braking from a lone 2.5 rad/s spike would carry the joint 1.56 rad on;
    // from the 2.0 rad/s cap it is 1.0 rad at 2 rad/s^2.
    let (mut c, mut h) = armed(1);
    h.feedback[0].velocity = 2.5;
    let reply = c.handle(
        2,
        Request::Stop {
            authority: auth(&c, 2),
        },
        &mut h,
    );
    assert!(reply.accepted, "{:?}", reply.reason);
    assert_eq!(c.status().state, State::Stopping);
    for now in 3..1500 {
        c.tick(now, &mut h);
    }
    assert_eq!(c.status().state, State::Stopped);
    assert!((c.status().joints[0].position - 1.0).abs() < 1e-9);
}

#[test]
fn clock_regression_latches_a_fault_and_a_stop_that_would_overrun_brakes_harder() {
    let (mut c, mut h) = armed(1);
    c.tick(0, &mut h);
    assert_eq!(c.status().reason, Reason::ClockRegression);
    assert!(!h.enabled);
    // At 2 rad/s^2 a joint at 2.99 moving 1 rad/s would stop 0.25 rad on, past the limit at 3:
    // it brakes harder, to stop at the limit, rather than cutting torque.
    let (mut c, mut h) = armed(1);
    let r = move_request(&c, 2, 1, 2.99, 1.0);
    c.handle(2, r, &mut h);
    c.tick(100, &mut h);
    assert_eq!(c.status().reason, Reason::LeaseExpired);
    assert_eq!(c.status().state, State::Stopping);
    assert!(h.enabled);
    for now in 101..200 {
        c.tick(now, &mut h);
    }
    assert!(c.status().joints[0].position <= 3.0);
    assert!((c.status().joints[0].position - 3.0).abs() < 1e-9);
}

#[test]
fn config_rejects_duplicate_names_nonfinite_and_invalid_gains() {
    let mut c = config(2);
    c.joints[1].name = c.joints[0].name.clone();
    assert!(c.validate().is_err());
    c = config(1);
    c.joints[0].stop_acceleration = f64::NAN;
    assert!(c.validate().is_err());
    c = config(1);
    c.joints[0].hold_kp = 21.0;
    assert!(c.validate().is_err());
}
