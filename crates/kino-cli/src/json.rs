//! Just enough JSON output for the reports.

use std::fmt::{self, Display};

/// A JSON object under construction, printed on one line.
#[derive(Default)]
pub(crate) struct Object(String);

impl Object {
    /// Adds a field whose value prints as valid JSON: a number, a boolean or another object.
    pub(crate) fn value(mut self, name: &str, value: impl Display) -> Self {
        let separator = if self.0.is_empty() { "" } else { "," };
        self.0 += &format!("{separator}\"{name}\":{value}");
        self
    }

    /// Adds a string that needs no escaping.
    pub(crate) fn text(self, name: &str, value: &'static str) -> Self {
        self.value(name, format_args!("\"{value}\""))
    }

    /// Adds an array of values that print as valid JSON.
    pub(crate) fn list(self, name: &str, items: impl IntoIterator<Item = impl Display>) -> Self {
        let items: Vec<_> = items.into_iter().map(|item| item.to_string()).collect();
        self.value(name, format_args!("[{}]", items.join(",")))
    }
}

impl Display for Object {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{{}}}", self.0)
    }
}
