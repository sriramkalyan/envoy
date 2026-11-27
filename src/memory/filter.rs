use super::MemoryError;
use serde_json::{Map, Number, Value};
use std::cmp::Ordering;

pub(super) fn validate(fields: &Map<String, Value>) -> Result<(), MemoryError> {
    for condition in fields.values() {
        validate_condition(condition, 0)?;
    }
    Ok(())
}

fn validate_condition(condition: &Value, depth: usize) -> Result<(), MemoryError> {
    if depth > 64 {
        return Err(MemoryError::Invalid("memory filter exceeds 64 levels"));
    }
    match condition {
        Value::Object(map) if map.keys().any(|key| key.starts_with('$')) => {
            for (key, operand) in map {
                match key.as_str() {
                    "$eq" | "$ne" => {}
                    "$lt" | "$lte" | "$gt" | "$gte" if operand.is_number() => {}
                    "$lt" | "$lte" | "$gt" | "$gte" => {
                        return Err(MemoryError::Invalid(
                            "ordering filters require a JSON number",
                        ));
                    }
                    _ => return Err(MemoryError::UnknownOperator(key.to_owned())),
                }
            }
        }
        Value::Object(map) => {
            for nested in map.values() {
                validate_condition(nested, depth + 1)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                validate_condition(item, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn matches(filter: &Map<String, Value>, document: &Value) -> bool {
    filter.iter().all(|(field, condition)| {
        condition_matches(document.get(field).unwrap_or(&Value::Null), condition)
    })
}

fn condition_matches(value: &Value, condition: &Value) -> bool {
    match condition {
        Value::Object(map) if map.keys().any(|key| key.starts_with('$')) => {
            map.iter().all(|(op, expected)| match op.as_str() {
                "$eq" => equal(value, expected),
                "$ne" => !equal(value, expected),
                _ => {
                    let (Value::Number(left), Value::Number(right)) = (value, expected) else {
                        return false;
                    };
                    matches!(
                        (op.as_str(), numbers(left, right)),
                        ("$lt" | "$lte", Some(Ordering::Less))
                            | ("$gt" | "$gte", Some(Ordering::Greater))
                            | ("$lte" | "$gte", Some(Ordering::Equal))
                    )
                }
            })
        }
        Value::Object(map) => value.is_object() && matches(map, value),
        Value::Array(items) => value.as_array().is_some_and(|values| {
            values.len() == items.len()
                && values
                    .iter()
                    .zip(items)
                    .all(|(v, c)| condition_matches(v, c))
        }),
        _ => equal(value, condition),
    }
}

fn equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => {
            numbers(a, b).map_or_else(|| a == b, |ord| ord == Ordering::Equal)
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| equal(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, v)| b.get(k).is_some_and(|w| equal(v, w)))
        }
        _ => left == right,
    }
}

fn integer(n: &Number) -> Option<i128> {
    n.as_i64()
        .map(i128::from)
        .or_else(|| n.as_u64().map(i128::from))
}

fn numbers(left: &Number, right: &Number) -> Option<Ordering> {
    // serde_json numbers are i64, u64, or finite f64. Keep integer comparisons
    // exact beyond the 53-bit precision of a float.
    match (integer(left), integer(right)) {
        (Some(a), Some(b)) => Some(a.cmp(&b)),
        (Some(a), None) => Some(int_float(a, right.as_f64()?)),
        (None, Some(b)) => Some(int_float(b, left.as_f64()?).reverse()),
        (None, None) => left.as_f64()?.partial_cmp(&right.as_f64()?),
    }
}

fn int_float(integer: i128, float: f64) -> Ordering {
    let floor = float.floor();
    match integer.cmp(&(floor as i128)) {
        Ordering::Equal if float != floor => Ordering::Less,
        other => other,
    }
}
