//! Minimal JSON Schema checks used by tools and input validators.
//!
//! Supported keywords: top-level and nested `type`, `required`, and `properties`.

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// Validate `data` against a small JSON Schema subset.
pub fn validate_basic_schema(data: &Value, schema: &Value) -> Result<()> {
    check_type(data, schema)?;
    let Some(obj) = data.as_object() else {
        return Ok(());
    };
    check_required(obj, schema)?;
    check_properties(obj, schema)
}

/// `type`: a value of another kind fails. Unknown type names pass.
fn check_type(data: &Value, schema: &Value) -> Result<()> {
    let Some(expected) = schema.get("type").and_then(Value::as_str) else {
        return Ok(());
    };
    let matches = match expected {
        "object" => data.is_object(),
        "array" => data.is_array(),
        "string" => data.is_string(),
        "number" => data.is_number(),
        "boolean" => data.is_boolean(),
        _ => true,
    };
    if !matches {
        bail!("Expected {expected}, got {}", value_type_name(data));
    }
    Ok(())
}

/// `required`: every listed property is present.
fn check_required(obj: &serde_json::Map<String, Value>, schema: &Value) -> Result<()> {
    let Some(required) = schema.get("required").and_then(Value::as_array) else {
        return Ok(());
    };
    for prop_name in required.iter().filter_map(Value::as_str) {
        if !obj.contains_key(prop_name) {
            bail!("Missing required property: {prop_name}");
        }
    }
    Ok(())
}

/// `properties`: each present property matches its own schema.
fn check_properties(obj: &serde_json::Map<String, Value>, schema: &Value) -> Result<()> {
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return Ok(());
    };
    for (key, prop_schema) in properties {
        if let Some(value) = obj.get(key) {
            validate_basic_schema(value, prop_schema)
                .with_context(|| format!("Property '{key}' validation failed"))?;
        }
    }
    Ok(())
}

/// Human-readable JSON value kind for error messages.
#[must_use]
pub const fn value_type_name(value: &Value) -> &'static str {
    match value {
        Value::Object(_) => "object",
        Value::Array(_) => "array",
        Value::String(_) => "string",
        Value::Number(_) => "number",
        Value::Bool(_) => "boolean",
        Value::Null => "null",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn error(data: &Value, schema: &Value) -> String {
        format!(
            "{:#}",
            validate_basic_schema(data, schema).expect_err("schema mismatch")
        )
    }

    #[test]
    fn reports_each_type_required_and_nested_mismatch() {
        let cases = [
            (
                json!(1),
                json!({"type": "object"}),
                "Expected object, got number",
            ),
            (
                json!({}),
                json!({"type": "array"}),
                "Expected array, got object",
            ),
            (
                json!([]),
                json!({"type": "string"}),
                "Expected string, got array",
            ),
            (
                json!("a"),
                json!({"type": "number"}),
                "Expected number, got string",
            ),
            (
                json!(null),
                json!({"type": "boolean"}),
                "Expected boolean, got null",
            ),
            (
                json!({"age": 1}),
                json!({"required": ["name"]}),
                "Missing required property: name",
            ),
            (
                json!({"name": 1}),
                json!({"properties": {"name": {"type": "string"}}}),
                "Property 'name' validation failed: Expected string, got number",
            ),
        ];
        for (data, schema, expected) in cases {
            assert_eq!(error(&data, &schema), expected, "{data} against {schema}");
        }
        assert!(validate_basic_schema(&json!(true), &json!({"type": "integer"})).is_ok());
        assert!(validate_basic_schema(&json!([1]), &json!({"required": ["name"]})).is_ok());
    }

    #[test]
    fn validates_type_required_and_nested() {
        let schema = json!({
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": { "type": "string" },
                "age": { "type": "number" }
            }
        });
        assert!(validate_basic_schema(&json!({"name": "a", "age": 1}), &schema).is_ok());
        assert!(validate_basic_schema(&json!({"age": 1}), &schema).is_err());
        assert!(validate_basic_schema(&json!({"name": 1}), &schema).is_err());
    }
}
