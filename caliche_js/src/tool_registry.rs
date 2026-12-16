//! JavaScript bindings for deferred/active tool registry controls.
#![expect(
    clippy::needless_pass_by_value,
    reason = "NAPI must own values converted from JavaScript arguments at the ABI boundary"
)]

use crate::builtin_tools::BuiltinTool;
use crate::get_runtime;
use caliche::agent::hooks::HookRegistry;
use caliche::agent::tools::common::block_on_in_workspace;
use caliche::agent::tools::execution::HookExecutionMiddleware;
use caliche::agent::tools::{Tool, ToolNameError, ToolRegistry};
use napi_derive::napi;
use serde_json::Value;
use std::sync::Arc;

/// Thin handle over the shared Rust [`ToolRegistry`].
#[napi(js_name = "ToolRegistry")]
#[derive(Clone)]
pub struct JsToolRegistry {
    pub(crate) inner: Arc<ToolRegistry>,
}

impl JsToolRegistry {
    pub(crate) const fn from_inner(inner: Arc<ToolRegistry>) -> Self {
        Self { inner }
    }
}

#[napi]
impl JsToolRegistry {
    /// Create an empty registry (useful for deferred/active catalog tests).
    #[napi(constructor, catch_unwind)]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ToolRegistry::new()),
        }
    }

    /// Register a tool without exposing it until [`Self::activate`].
    #[napi(catch_unwind)]
    pub fn register_deferred(&self, tool: &BuiltinTool) {
        self.inner.register_deferred(Arc::clone(&tool.inner));
    }

    /// Register a tool and keep current active-set semantics.
    #[napi(catch_unwind)]
    pub fn register(&self, tool: &BuiltinTool) {
        self.inner.register(Arc::clone(&tool.inner));
    }

    /// Activate named tools (creating an active set if unrestricted). Throws for an unknown or ambiguous name.
    #[napi(catch_unwind)]
    pub fn activate(&self, names: Vec<String>) -> napi::Result<()> {
        self.inner.activate(names).map_err(name_error)
    }

    /// Deactivate named tools. Throws for an unknown or ambiguous name.
    #[napi(catch_unwind)]
    pub fn deactivate(&self, names: Vec<String>) -> napi::Result<()> {
        self.inner.deactivate(names).map_err(name_error)
    }

    /// Replace the active set. Pass `null`/`undefined` to activate all registered tools. Throws for an unknown or ambiguous name.
    #[napi(catch_unwind)]
    pub fn set_active_tools(&self, names: Option<Vec<String>>) -> napi::Result<()> {
        match names {
            Some(names) => self.inner.set_active_tools(Some(names)).map_err(name_error),
            None => {
                self.inner.activate_all();
                Ok(())
            }
        }
    }

    /// Clear the active filter so every registered tool is active.
    #[napi(catch_unwind)]
    pub fn activate_all(&self) {
        self.inner.activate_all();
    }

    #[napi(catch_unwind)]
    pub fn is_active(&self, name: String) -> bool {
        self.inner.is_active(&name)
    }

    #[napi(catch_unwind)]
    pub fn active_tool_names(&self) -> Vec<String> {
        self.inner.active_tool_names()
    }

    /// Execute a tool by name through the tool gate (honors active-set
    /// filtering).
    ///
    /// `workspace` is the root the filesystem tools may use; without it,
    /// every filesystem call is refused. It must be an existing absolute
    /// directory, used canonical; any other path is an error. A refused call returns
    /// `success: false` and the tool does not run.
    ///
    /// # Errors
    ///
    /// Returns a NAPI error when validation, synchronization, serialization,
    /// or an underlying runtime operation fails.
    #[napi]
    pub async fn execute(
        &self,
        name: String,
        arguments: Value,
        workspace: Option<String>,
    ) -> napi::Result<Value> {
        let workspace = caller_workspace(workspace)?;
        let registry = Arc::clone(&self.inner);
        let handle = tokio::runtime::Handle::current();
        let result = tokio::task::spawn_blocking(move || {
            let root = workspace.clone().map(std::path::PathBuf::from);
            block_on_in_workspace(
                &handle,
                root,
                tool_gate(workspace).run(&registry, &name, arguments),
            )
        })
        .await
        .map_err(|err| napi::Error::from_reason(format!("tool call failed: {err}")))?;
        Ok(tool_result_to_value(result))
    }

    /// Schemas currently exposed to the model (active tools only).
    #[napi(catch_unwind)]
    pub fn get_tool_schemas(&self) -> Vec<Value> {
        self.inner
            .get_tool_schemas()
            .iter()
            .map(|schema| {
                serde_json::json!({
                    "name": schema.name.as_ref(),
                    "description": schema.description.as_ref(),
                    "parameters": {
                        "type": schema.parameters.schema_type.as_ref(),
                        "properties": schema.parameters.properties,
                        "required": schema.parameters.required.iter().map(std::convert::AsRef::as_ref).collect::<Vec<_>>(),
                    },
                })
            })
            .collect()
    }

    #[napi(catch_unwind)]
    pub fn list(&self) -> Vec<Value> {
        self.inner
            .list()
            .into_iter()
            .map(|(name, description, parameters)| {
                serde_json::json!({
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                })
            })
            .collect()
    }
}

fn tool_result_to_value(result: caliche::agent::tools::ToolResult) -> Value {
    let mut obj = serde_json::json!({
        "success": result.success,
        "content": result.content,
    });
    if let Some(err) = result.error {
        obj["error"] = Value::String(err);
    }
    if let Some(payload) = result.typed_payload {
        obj["typed_payload"] = payload;
    }
    obj
}

/// The workspace a JavaScript caller named, as an existing absolute
/// directory made canonical.
///
/// # Errors
///
/// Returns a NAPI error when the path is relative, missing, not a
/// directory or not UTF-8.
fn caller_workspace(workspace: Option<String>) -> napi::Result<Option<String>> {
    workspace
        .map(|path| {
            caliche::policy::caller_workspace_root(&path)
                .and_then(|root| {
                    root.into_os_string()
                        .into_string()
                        .map_err(|_| format!("workspace is not UTF-8: {path}"))
                })
                .map_err(napi::Error::from_reason)
        })
        .transpose()
}

/// The tool gate for a call from JavaScript.
fn tool_gate(workspace: Option<String>) -> HookExecutionMiddleware {
    let gate = HookExecutionMiddleware::new(HookRegistry::new());
    match workspace {
        // The caller names the workspace, which approves edits inside it.
        // Writes outside it or to `.git`, and every other ask, are still
        // refused: no one is there to answer.
        Some(root) => gate
            .with_workspace(root)
            .with_overlay(caliche::policy::ModeOverlay::AcceptEdits),
        None => gate,
    }
}

/// Shared helper used by `BuiltinTool::execute`: runs the tool through the
/// tool gate.
///
/// # Errors
///
/// Returns a NAPI error when validation, synchronization, serialization,
/// or an underlying runtime operation fails.
pub fn execute_tool(
    tool: Arc<dyn Tool>,
    arguments: Value,
    workspace: Option<String>,
) -> napi::Result<Value> {
    let workspace = caller_workspace(workspace)?;
    let rt = get_runtime()?;
    let root = workspace.clone().map(std::path::PathBuf::from);
    let result = block_on_in_workspace(rt.handle(), root, async move {
        tool_gate(workspace)
            .run_tool(tool.as_ref(), arguments)
            .await
    });
    Ok(tool_result_to_value(result))
}

/// A requested name that selects no tool, thrown as an `Error`.
fn name_error(error: ToolNameError) -> napi::Error {
    napi::Error::from_reason(error.to_string())
}
