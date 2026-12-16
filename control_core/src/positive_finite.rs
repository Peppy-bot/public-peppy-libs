//! A floating-point magnitude that has already proven itself usable.

use thiserror::Error;

/// A number that cannot bound anything.
#[derive(Debug, Clone, Copy, Error)]
#[error("must be a positive finite number, got {0}")]
pub struct NotPositiveFinite(pub f64);

/// A positive, finite `f64`: holding one is the proof.
///
/// NaN and the infinities cannot be inside it, so a clamp or a divisor built
/// against one cannot be silently disabled, and a value that was never
/// checked cannot be passed where a `PositiveFinite` is expected. The name
/// states the invariant and nothing more; whether it is a ceiling, a floor or
/// a rate is the caller's meaning to give.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct PositiveFinite(f64);

impl PositiveFinite {
    /// The only way to obtain one.
    pub fn parse(value: f64) -> Result<Self, NotPositiveFinite> {
        (value.is_finite() && value > 0.0)
            .then_some(Self(value))
            .ok_or(NotPositiveFinite(value))
    }

    /// The value of the field `field` of a request off the wire, such as a
    /// tolerance, or the refusal naming the field, in the words of
    /// [`NotPositiveFinite`].
    pub fn parse_field(field: &str, value: f64) -> Result<Self, String> {
        Self::parse(value).map_err(|refusal| format!("{field} {refusal}"))
    }

    /// The value of the `$optional` field `field` of a request off the wire:
    /// none when the request leaves it out, which gives `when_absent`, such as
    /// "no bound"; or the refusal, naming the field and its value and saying
    /// to leave it out for `when_absent`.
    pub fn parse_optional_field(
        field: &str,
        value: Option<f64>,
        when_absent: &str,
    ) -> Result<Option<Self>, String> {
        value
            .map(Self::parse)
            .transpose()
            .map_err(|NotPositiveFinite(value)| {
                let rule = if value.is_finite() {
                    "above 0"
                } else {
                    "a finite number"
                };
                format!("`{field}` must be {rule}, got {value}: leave it out for {when_absent}")
            })
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl std::fmt::Display for PositiveFinite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_that_is_not_positive_and_finite_is_refused() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, -1.0] {
            assert!(
                PositiveFinite::parse(value).is_err(),
                "{value} must be refused"
            );
        }
    }

    #[test]
    fn a_parsed_value_is_held_unchanged() {
        assert_eq!(PositiveFinite::parse(0.25).unwrap().get(), 0.25);
        assert_eq!(
            PositiveFinite::parse(f64::MIN_POSITIVE).unwrap().get(),
            f64::MIN_POSITIVE
        );
    }

    // A field of a request takes a positive finite number, and its refusal names
    // the field and the value.
    #[test]
    fn a_field_takes_a_positive_number_and_its_refusal_names_it() {
        assert_eq!(
            PositiveFinite::parse_field("settle_position_tolerance_m", 0.02)
                .map(PositiveFinite::get),
            Ok(0.02)
        );
        assert_eq!(
            PositiveFinite::parse_field("settle_position_tolerance_m", 0.0)
                .map(PositiveFinite::get),
            Err("settle_position_tolerance_m must be a positive finite number, got 0".to_string())
        );
    }

    #[test]
    fn an_optional_field_left_out_is_none_and_a_positive_one_is_held() {
        let timeout =
            |value| PositiveFinite::parse_optional_field("timeout_s", value, "no bound").unwrap();
        assert_eq!(timeout(None), None);
        assert_eq!(timeout(Some(2.5)).map(PositiveFinite::get), Some(2.5));
    }

    /// The refusals of an optional field, which control_core_py's suite holds too.
    const REFUSALS: &str = include_str!("../tests/fixtures/optional_positive_refusals.tsv");

    #[test]
    fn an_optional_field_is_refused_in_the_words_of_the_table() {
        let rows = REFUSALS.lines().filter(|line| !line.starts_with('#'));
        for row in rows.clone() {
            let [value, field, when_absent, message] = row.split('\t').collect::<Vec<_>>()[..]
            else {
                panic!("a row gives a value, a field, its absence and a message: {row}");
            };
            let value = value.parse().expect("a number");
            assert_eq!(
                PositiveFinite::parse_optional_field(field, Some(value), when_absent),
                Err(message.to_string())
            );
        }
        assert!(rows.count() > 0, "the table holds refusals");
    }
}
