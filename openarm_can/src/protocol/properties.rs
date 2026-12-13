//! Properties of the wire codec over drawn commands, payloads and register readings.
//!
//! An MIT command with any non-finite field is refused. A finite one clamps into the
//! model's ranges, each field truncates to a read-back value at or below its clamped
//! value and within one quantization step of it, and each field sits in its own bits. A
//! POS_FORCE command is refused exactly when its speed is non-finite or its position does
//! not fit a finite f32; an accepted one carries the nearest f32 position, and its speed
//! and torque truncate the same way. A torque-current limit is accepted exactly on
//! `0..=1`. Decoding a payload of any length never panics: a state decodes from 8 bytes or
//! more into finite values within the model's ranges, and a parameter reply decodes
//! exactly when it is addressed to the motor. A scale register matches its decode scale
//! within the tolerance and never beyond it. The thresholds a motor's registers imply
//! keep the continuous rating, never raise the datasheet peak, and sit under the trip
//! they come from.
use super::*;
use crate::bus::CAN_SFF_MAX;
use hegel::TestCase;
use hegel::generators as gs;

/// Slack on a bound the code reaches through f64 arithmetic, as a fraction of the
/// bound's quantization step or tolerance. The largest single rounding there is an ulp
/// of the DMH3510's 280 rad/s scale against the 1e-3 scale tolerance, 6e-11 of it, and
/// 1e-9 covers the few roundings each bound adds up.
const ROUNDING_SLACK: f64 = 1e-9;

static NON_FINITE: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

/// Bits in an 8-byte command frame.
const FRAME_BITS: u32 = 64;

/// Any f64, NaN and the infinities included.
fn any_floats() -> gs::FloatGenerator<f64> {
    gs::floats()
}

fn finite_floats() -> gs::FloatGenerator<f64> {
    gs::floats().allow_nan(false).allow_infinity(false)
}

/// A value within `min..=max`, or one drawn from `rest`, mostly far outside the range.
fn within_or(
    min: f64,
    max: f64,
    rest: gs::FloatGenerator<f64>,
) -> impl gs::PrintableGenerator<f64> {
    hegel::one_of!(gs::floats().min_value(min).max_value(max), rest)
}

fn motor_types() -> gs::SampledFromGenerator<'static, MotorType> {
    gs::sampled_from(MotorType::ALL.to_vec())
}

/// Send ids from 0 to `max`, the top of the range `MotorSlot::new` admits.
fn send_ids(max: u32) -> gs::IntegerGenerator<u32> {
    gs::integers::<u32>().min_value(0).max_value(max)
}

/// Whether `read` is what a truncating quantizer reads back for `expected`: at or below
/// it, and within one `step` of it.
fn truncated_within_one_step(read: f64, expected: f64, step: f64) -> bool {
    read <= expected + step * ROUNDING_SLACK && expected - read <= step * (1.0 + ROUNDING_SLACK)
}

/// One quantized field of an MIT command: the range it clamps to and its width on the
/// wire.
#[derive(Debug, Clone, Copy)]
struct Field {
    name: &'static str,
    min: f64,
    max: f64,
    bits: u32,
}

impl Field {
    fn symmetric(name: &'static str, full_scale: f64, bits: u32) -> Self {
        Self {
            name,
            min: -full_scale,
            max: full_scale,
            bits,
        }
    }

    /// The value between two adjacent codes.
    fn step(self) -> f64 {
        self.value(1) - self.value(0)
    }

    fn value(self, code: u16) -> f64 {
        dequantize(code, self.min, self.max, self.bits)
    }
}

/// The MIT command fields of `motor_type` in wire order, packed back to back from the
/// frame's first bit: position, velocity, kp, kd, torque.
fn mit_fields(motor_type: MotorType) -> [Field; 5] {
    let lim = motor_type.limits();
    [
        Field::symmetric("position", lim.p_max, POSITION_BITS),
        Field::symmetric("velocity", lim.v_max, VELOCITY_BITS),
        Field {
            name: "kp",
            min: 0.0,
            max: KP_MAX,
            bits: GAIN_BITS,
        },
        Field {
            name: "kd",
            min: 0.0,
            max: KD_MAX,
            bits: GAIN_BITS,
        },
        Field::symmetric("torque", lim.t_max, TORQUE_BITS),
    ]
}

/// Each field's bits in the frame read as one big-endian word.
fn field_masks(fields: [Field; 5]) -> [u64; 5] {
    std::array::from_fn(|i| {
        let end = FRAME_BITS - fields[..=i].iter().map(|f| f.bits).sum::<u32>();
        u64::from(top_code(fields[i].bits)) << end
    })
}

fn frame_word(frame: &OutFrame) -> u64 {
    u64::from_be_bytes(frame.data)
}

/// The code each field carries in `frame`.
fn field_codes(frame: &OutFrame, masks: [u64; 5]) -> [u16; 5] {
    let word = frame_word(frame);
    masks.map(|mask| {
        u16::try_from((word & mask) >> mask.trailing_zeros()).expect("a field is at most 16 bits")
    })
}

/// `mit_frame` over `values` in wire order: position, velocity, kp, kd, torque.
fn encode_mit(motor_type: MotorType, send_id: u32, values: [f64; 5]) -> Result<OutFrame> {
    let [q, dq, kp, kd, tau] = values;
    mit_frame(motor_type, send_id, kp, kd, q, dq, tau)
}

/// A state payload carrying the position, velocity and torque codes in bytes 1 to 5,
/// big-endian and back to back, with status 0 and 0 C temperatures.
fn state_payload([q, dq, tau]: [u16; 3]) -> [u8; 8] {
    ((u64::from(q) << 40) | (u64::from(dq) << 28) | (u64::from(tau) << 16)).to_be_bytes()
}

/// An MIT command for `motor_type` in wire order, each field within its range or any
/// finite value.
#[hegel::composite]
fn mit_commands(tc: &TestCase, motor_type: MotorType) -> [f64; 5] {
    mit_fields(motor_type).map(|f| tc.draw(within_or(f.min, f.max, finite_floats())))
}

#[hegel::test]
fn an_mit_command_with_a_non_finite_field_is_refused(tc: TestCase) {
    let motor_type = tc.draw(motor_types());
    let finite = tc.draw(mit_commands(motor_type));
    let poison: [Option<f64>; 5] = tc.draw(gs::arrays(gs::optional(gs::sampled_from(
        NON_FINITE.as_slice(),
    ))));
    tc.assume(poison.iter().any(Option::is_some));
    let command = std::array::from_fn(|i| poison[i].unwrap_or(finite[i]));
    let refused = encode_mit(motor_type, 1, command);
    assert!(
        matches!(refused, Err(CanError::NonFiniteCommand(v)) if !v.is_finite()),
        "{command:?} gave {refused:?}"
    );
}

#[hegel::test]
fn a_finite_mit_command_clamps_into_range_and_reads_back_within_one_step(tc: TestCase) {
    let motor_type = tc.draw(motor_types());
    let send_id = tc.draw(send_ids(CAN_SFF_MAX));
    let command = tc.draw(mit_commands(motor_type));
    let frame = encode_mit(motor_type, send_id, command).expect("a finite command encodes");
    assert_eq!(frame.id, send_id);
    let fields = mit_fields(motor_type);
    let codes = field_codes(&frame, field_masks(fields));
    let [q, dq, kp, kd, tau] = codes;
    let state =
        parse_state(motor_type, &state_payload([q, dq, tau])).expect("an 8-byte payload decodes");
    let read_back = [
        state.position,
        state.velocity,
        fields[2].value(kp),
        fields[3].value(kd),
        state.torque,
    ];
    for ((field, value), read) in fields.into_iter().zip(command).zip(read_back) {
        let clamped = value.clamp(field.min, field.max);
        assert!(
            (field.min..=field.max).contains(&read),
            "{} reads back {read}, outside {}..={}",
            field.name,
            field.min,
            field.max
        );
        assert!(
            truncated_within_one_step(read, clamped, field.step()),
            "{} {value} clamps to {clamped} and reads back {read}",
            field.name
        );
    }
}

#[hegel::test]
fn each_mit_field_owns_its_own_bits(tc: TestCase) {
    let motor_type = tc.draw(motor_types());
    let command = tc.draw(mit_commands(motor_type));
    let fields = mit_fields(motor_type);
    let encode = |values| frame_word(&encode_mit(motor_type, 1, values).expect("finite"));
    let alone: [u64; 5] = std::array::from_fn(|i| {
        encode(std::array::from_fn(|j| {
            if j == i { command[j] } else { fields[j].min }
        }))
    });
    for ((field, word), mask) in fields.iter().zip(alone).zip(field_masks(fields)) {
        assert_eq!(
            word & !mask,
            0,
            "{} alone sets bits outside its own: {word:#018x}",
            field.name
        );
    }
    assert_eq!(
        alone.iter().fold(0, |frame, word| frame | word),
        encode(command),
        "the fields encoded alone do not combine into the command"
    );
}

/// The span between `f32::MAX` and the f32 below it.
fn f32_top_step() -> f64 {
    f64::from(f32::MAX) - f64::from(f32::MAX.next_down())
}

/// The magnitude from which an f64 rounds to an infinite f32: half a step above
/// `f32::MAX`, where the tie rounds to even, which is infinity.
fn f32_overflow() -> f64 {
    f64::from(f32::MAX) + f32_top_step() / 2.0
}

/// Any f64, or a magnitude within one f32 step of `f32::MAX`.
fn positions() -> impl gs::PrintableGenerator<f64> {
    let (top, step) = (f64::from(f32::MAX), f32_top_step());
    hegel::one_of!(
        any_floats(),
        gs::floats().min_value(top - step).max_value(top + step),
        gs::floats().min_value(-top - step).max_value(-top + step),
    )
}

#[hegel::test]
fn a_pos_force_command_is_refused_exactly_when_the_wire_cannot_carry_it(tc: TestCase) {
    let send_id = tc.draw(send_ids(CAN_SFF_MAX - POS_FORCE_ID_OFFSET));
    let position = tc.draw(positions());
    let speed = tc.draw(within_or(0.0, POS_FORCE_SPEED_MAX, any_floats()));
    let torque_pu = tc.draw(gs::floats().min_value(0.0).max_value(1.0));
    let torque = TorquePu::new(torque_pu).expect("0..=1 is a torque-current limit");
    let carried = position.abs() < f32_overflow() && speed.is_finite();

    let encoded = pos_force_frame(send_id, position, speed, torque);
    let Ok(frame) = encoded else {
        assert!(
            matches!(encoded, Err(CanError::NonFiniteCommand(_))),
            "{encoded:?}"
        );
        assert!(!carried, "position {position}, speed {speed} refused");
        return;
    };
    assert!(carried, "position {position}, speed {speed} encoded");
    assert_eq!(frame.id, send_id + POS_FORCE_ID_OFFSET);
    let [p0, p1, p2, p3, s0, s1, t0, t1] = frame.data;
    let wire_position = f32::from_le_bytes([p0, p1, p2, p3]);
    assert!(
        wire_position.is_finite()
            && f64::from(wire_position.next_down()) <= position
            && position <= f64::from(wire_position.next_up()),
        "position {position} goes on the wire as {wire_position}"
    );
    let speed_read = f64::from(u16::from_le_bytes([s0, s1])) / POS_FORCE_SPEED_SCALE;
    let speed_clamped = speed.clamp(0.0, POS_FORCE_SPEED_MAX);
    assert!(
        speed_read <= POS_FORCE_SPEED_MAX
            && truncated_within_one_step(speed_read, speed_clamped, POS_FORCE_SPEED_SCALE.recip()),
        "speed {speed} clamps to {speed_clamped} and reads back {speed_read}"
    );
    let torque_read = f64::from(u16::from_le_bytes([t0, t1])) / POS_FORCE_TORQUE_SCALE;
    assert!(
        torque_read <= 1.0
            && truncated_within_one_step(torque_read, torque_pu, POS_FORCE_TORQUE_SCALE.recip()),
        "torque {torque_pu} reads back {torque_read}"
    );
}

#[hegel::test]
fn a_torque_current_limit_is_accepted_exactly_on_zero_to_one(tc: TestCase) {
    let value = tc.draw(within_or(0.0, 1.0, any_floats()));
    let in_range = (0.0..=1.0).contains(&value);
    match TorquePu::new(value) {
        Ok(torque) => {
            assert!(in_range, "{value} accepted");
            assert_eq!(torque.0.to_bits(), value.to_bits());
        }
        Err(error) => {
            assert!(!in_range, "{value} refused");
            assert!(
                matches!(error, CanError::TorqueOutOfRange(v) if v.to_bits() == value.to_bits()),
                "{error:?} for {value}"
            );
        }
    }
}

#[hegel::test]
fn any_state_payload_decodes_without_panicking_into_the_models_ranges(tc: TestCase) {
    let motor_type = tc.draw(motor_types());
    let data = tc.draw(gs::binary());
    let decoded = parse_state(motor_type, &data);
    let Some(head) = data.first_chunk::<8>() else {
        assert_eq!(decoded, None, "{data:?} is shorter than a state");
        return;
    };
    let state = decoded.expect("a payload of 8 bytes or more decodes");
    assert_eq!(
        parse_state(motor_type, head),
        Some(state),
        "bytes past the eighth changed the decode"
    );
    let lim = motor_type.limits();
    for (name, value, full_scale) in [
        ("position", state.position, lim.p_max),
        ("velocity", state.velocity, lim.v_max),
        ("torque", state.torque, lim.t_max),
    ] {
        assert!(
            value.is_finite() && value.abs() <= full_scale,
            "{name} {value} outside +-{full_scale} from {head:?}"
        );
    }
    assert_eq!(
        [state.temp_mos_c, state.temp_rotor_c],
        [f64::from(head[6]), f64::from(head[7])]
    );
    assert_ne!(state.status, MotorStatus::Unreported);
}

/// The opcodes of the parameter query and write frames this driver sends.
fn param_opcodes() -> Vec<u8> {
    vec![
        query_param_frame(0, 0).data[2],
        ctrl_mode_frame(0, ControlMode::Mit).data[2],
    ]
}

/// Payloads of any length: arbitrary bytes, or a prefix of a frame addressed to
/// `send_id` with a parameter opcode or any other byte, then any tail.
#[hegel::composite]
fn param_payloads(tc: &TestCase, send_id: u32) -> Vec<u8> {
    let tail = tc.draw(gs::binary());
    if tc.draw(gs::booleans()) {
        return tail;
    }
    let [lo, hi, ..] = send_id.to_le_bytes();
    let opcode = tc.draw(hegel::one_of!(
        gs::sampled_from(param_opcodes()),
        gs::integers::<u8>()
    ));
    let frame: Vec<u8> = [lo, hi, opcode].into_iter().chain(tail).collect();
    let kept = tc.draw(gs::integers::<usize>().min_value(0).max_value(frame.len()));
    frame[..kept].to_vec()
}

#[hegel::test]
fn any_payload_is_a_param_reply_exactly_when_addressed_to_the_motor(tc: TestCase) {
    let send_id = tc.draw(send_ids(CAN_SFF_MAX));
    let data = tc.draw(param_payloads(send_id));
    let [lo, hi, ..] = send_id.to_le_bytes();
    let addressed = matches!(
        data.as_slice(),
        [a, b, opcode, ..] if [*a, *b] == [lo, hi] && param_opcodes().contains(opcode)
    );
    assert_eq!(is_param_frame(send_id, &data), addressed, "{data:?}");
    let reply = parse_param_reply(send_id, &data);
    let Some(head) = data.first_chunk::<8>().filter(|_| addressed) else {
        assert_eq!(reply, None, "{data:?}");
        return;
    };
    let (rid, value) = reply.expect("an addressed payload of 8 bytes decodes");
    assert_eq!(rid, head[3]);
    let raw = [head[4], head[5], head[6], head[7]];
    let wire = if rid_is_integer(rid) {
        f64::from(u32::from_le_bytes(raw))
    } else {
        f64::from(f32::from_le_bytes(raw))
    };
    assert_eq!(value.to_bits(), wire.to_bits(), "{data:?}");
}

#[hegel::test]
fn a_scale_reading_matches_within_the_tolerance_and_never_beyond_it(tc: TestCase) {
    let motor_type = tc.draw(motor_types());
    let scale_params: Vec<MotorParam> = MotorParam::ALL
        .into_iter()
        .filter(|&param| motor_type.decode_full_scale(param).is_some())
        .collect();
    let param = tc.draw(gs::sampled_from(scale_params));
    let scale = motor_type.decode_full_scale(param).expect("a scale param");
    let offset = tc.draw(within_or(-SCALE_TOLERANCE, SCALE_TOLERANCE, any_floats()));
    let matches = motor_type
        .scale_matches(param, scale + offset)
        .expect("a scale param");
    let inside = offset.abs() <= SCALE_TOLERANCE * (1.0 - ROUNDING_SLACK);
    let outside = offset.is_nan() || offset.abs() >= SCALE_TOLERANCE * (1.0 + ROUNDING_SLACK);
    assert!(!inside || matches, "{scale} + {offset} does not match");
    assert!(!outside || !matches, "{scale} + {offset} matches");
}

#[hegel::test]
fn register_thresholds_keep_the_rating_never_raise_the_peak_and_sit_under_the_trip(tc: TestCase) {
    let rated: Vec<MotorType> = MotorType::ALL
        .into_iter()
        .filter(|motor_type| motor_type.ratings().is_some())
        .collect();
    let torque_scales: Vec<f64> = MotorType::ALL.map(|t| t.limits().t_max).to_vec();
    let datasheet = tc
        .draw(gs::sampled_from(rated))
        .ratings()
        .expect("drawn from the rated models");
    let over_current = tc.draw(gs::optional(within_or(0.0, 1.0, any_floats())));
    let torque_max = tc.draw(gs::optional(hegel::one_of!(
        gs::sampled_from(torque_scales),
        any_floats()
    )));
    let effective = EffectiveRatings::from_registers(datasheet, over_current, torque_max);
    let ratings = effective.ratings;

    let expected_trip = over_current
        .zip(torque_max)
        .filter(|&(fraction, scale)| {
            fraction > 0.0 && fraction <= 1.0 && scale.is_finite() && scale > 0.0
        })
        .map(|(fraction, scale)| fraction * scale);
    assert_eq!(effective.trip_nm, expected_trip);
    assert_eq!(ratings.rated_nm(), datasheet.rated_nm());
    assert!(
        ratings.peak_nm() <= datasheet.peak_nm(),
        "{ratings:?} raised"
    );
    assert_eq!(effective.is_tightened(), ratings != datasheet);

    let Some(trip) = effective.trip_nm else {
        assert_eq!(ratings, datasheet);
        assert!(!effective.trip_too_low);
        return;
    };
    let threshold = trip * TRIP_MARGIN;
    assert_eq!(effective.trip_too_low, threshold <= datasheet.rated_nm());
    assert!(!effective.trip_too_low || ratings == datasheet);
    assert!(
        !effective.is_tightened() || (ratings.peak_nm() == threshold && ratings.peak_nm() < trip),
        "{ratings:?} against a {trip} Nm trip"
    );
}
