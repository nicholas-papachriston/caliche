//! Comprehensive workflow tests for critical agent usage patterns

use caliche::AgentBuilder;
use caliche::memory::BufferMemoryConfig;
use caliche::prelude::ProviderType;
use caliche::templates::variables::VariableDefinition;
use caliche::templates::{TemplateLoader, TemplateRegistry};
use serde_json::json;
use serial_test::serial;

fn require_lmstudio_opt_in() {
    assert_eq!(
        std::env::var("CALICHE_RUN_LMSTUDIO_INTEGRATION").as_deref(),
        Ok("true"),
        "CALICHE_RUN_LMSTUDIO_INTEGRATION must be true when this ignored test runs"
    );
}

fn sample_template_variables(
    template: &caliche::templates::AgentTemplate,
) -> Option<std::collections::HashMap<String, serde_json::Value>> {
    let vars = template.variables.as_ref()?;
    let values = vars
        .variables
        .iter()
        .map(|(name, definition)| {
            let value = match definition {
                VariableDefinition::String { default, .. } => {
                    json!(default.as_deref().unwrap_or("sample"))
                }
                VariableDefinition::Integer { default, min, .. } => {
                    json!(default.unwrap_or_else(|| min.unwrap_or(1)))
                }
                VariableDefinition::Enum {
                    values, default, ..
                } => json!(
                    default
                        .as_deref()
                        .or_else(|| values.first().map(String::as_str))
                        .unwrap_or("sample")
                ),
                VariableDefinition::Boolean { default, .. } => json!(default.unwrap_or(false)),
            };
            (name.clone(), value)
        })
        .collect();

    Some(values)
}

/// Builds the agent with a mock provider (no network, no API key) and
/// returns the system prompt the built agent holds.
async fn built_system_prompt(builder: AgentBuilder) -> anyhow::Result<String> {
    let service = builder
        .provider_instance(std::sync::Arc::new(caliche::testing::MockProvider::new(
            vec![],
        )))
        .build()
        .await?;
    service
        .snapshot_settings()
        .system_prompt
        .ok_or_else(|| anyhow::anyhow!("the built agent has no system prompt"))
}

/// Builds `builder` with its configured provider and a placeholder API key,
/// as a caller with credentials would.
async fn built_with_test_key(builder: AgentBuilder) -> anyhow::Result<caliche::AgentService> {
    builder
        .credential_provider(std::sync::Arc::new(
            caliche::traits::credentials::StaticCredentialProvider::new(
                caliche::traits::credentials::Credentials::ApiKey("test-key".to_string()),
            ),
        ))
        .build()
        .await
}

/// The first line of `templates/rag_agent.yaml`'s system prompt, with the
/// `collection_name` variable at its default.
const RAG_PROMPT_START: &str =
    "You are a research analyst grounded in a private corpus indexed under collection `default`.";

fn assert_rag_prompt(prompt: &str) {
    assert!(
        prompt.starts_with(RAG_PROMPT_START),
        "the built agent holds the RAG template's prompt, got: {prompt}"
    );
}

#[tokio::test]
#[ignore = "requires LM Studio; set CALICHE_RUN_LMSTUDIO_INTEGRATION=true and run with --ignored"]
#[serial]
async fn test_basic_chat_workflow() {
    require_lmstudio_opt_in();

    let mut agent = AgentBuilder::new()
        .provider(ProviderType::LMStudio)
        .model("local-model".to_string())
        .build()
        .await
        .expect("Failed to build agent");

    // Basic chat
    let response = agent.chat("Say hello").await.expect("Chat failed");
    assert!(!response.text().is_empty());
    assert!(response.usage().total_tokens.is_some());
}

#[tokio::test]
#[ignore = "requires LM Studio; set CALICHE_RUN_LMSTUDIO_INTEGRATION=true and run with --ignored"]
#[serial]
async fn test_multi_turn_conversation() {
    require_lmstudio_opt_in();

    let mut agent = AgentBuilder::new()
        .provider(ProviderType::LMStudio)
        .model("local-model".to_string())
        .buffer_memory(BufferMemoryConfig {
            max_tokens: 1000,
            min_messages: 1,
            preserve_system: true,
            summary_placeholder: true,
        })
        .build()
        .await
        .expect("Failed to build agent");

    // First turn
    let response1 = agent.chat("My name is Alice").await.expect("Chat failed");
    assert!(!response1.text().is_empty());

    // Second turn - should remember context
    let response2 = agent.chat("What's my name?").await.expect("Chat failed");
    assert!(response2.text().to_lowercase().contains("alice"));
}

#[tokio::test]
#[ignore = "requires LM Studio; set CALICHE_RUN_LMSTUDIO_INTEGRATION=true and run with --ignored"]
#[serial]
async fn test_tool_execution_workflow() {
    require_lmstudio_opt_in();

    let mut agent = AgentBuilder::new()
        .provider(ProviderType::LMStudio)
        .model("local-model".to_string())
        .enable_tool("calculator")
        .build()
        .await
        .expect("Failed to build agent");

    // Agent should use calculator tool
    let response = agent
        .chat("Calculate 123 * 456")
        .await
        .expect("Chat failed");
    assert!(response.text().contains("56088") || response.text().contains("56,088"));
}

#[tokio::test]
#[ignore = "requires LM Studio; set CALICHE_RUN_LMSTUDIO_INTEGRATION=true and run with --ignored"]
#[serial]
async fn test_streaming_workflow() {
    require_lmstudio_opt_in();

    let agent = AgentBuilder::new()
        .provider(ProviderType::LMStudio)
        .model("local-model".to_string())
        .build()
        .await
        .expect("Failed to build agent");

    let mut stream = agent.stream_chat("Count from 1 to 5");
    let mut chunks = Vec::new();
    let mut has_text = false;

    use futures_util::StreamExt;
    while let Some(event) = stream.next().await {
        let event = event.expect("Stream error");
        chunks.push(event.clone());

        match event {
            caliche::messages::StreamEvent::TextChunk { .. } => {
                has_text = true;
            }
            _ => {}
        }
    }

    assert!(!chunks.is_empty());
    assert!(has_text);
}

#[tokio::test]
async fn test_template_to_agent_workflow() {
    let loader = TemplateLoader::new();
    let template = loader
        .load_template("templates/rag_agent.yaml")
        .await
        .expect("Failed to load template");

    // Test that template can be instantiated (without actually building agent)
    let builder = template.instantiate().await.expect("Failed to instantiate");
    assert_rag_prompt(
        &built_system_prompt(builder)
            .await
            .expect("a mock-provider agent builds without credentials"),
    );
}

#[tokio::test]
async fn test_template_search_workflow() {
    let mut registry = TemplateRegistry::new();
    registry.add_template_dir("templates");
    registry
        .load_templates()
        .await
        .expect("Failed to load templates");

    // Search workflow
    use caliche::templates::TemplateSearchFilters;
    let filters = TemplateSearchFilters {
        query: Some("rag".to_string()),
        ..Default::default()
    };

    let results = registry.search(&filters);
    let mut ids: Vec<String> = results.iter().map(|template| template.id()).collect();
    ids.sort();
    assert_eq!(
        ids,
        ["coding_assistant:2.0.0", "rag_research_agent:2.0.0"],
        "the bundled templates that match \"rag\""
    );

    // A search result can be instantiated and built.
    let template = results
        .iter()
        .find(|template| template.id() == "rag_research_agent:2.0.0")
        .expect("the RAG template is a search result");
    let builder = template.instantiate().await.expect("Failed to instantiate");
    assert_rag_prompt(
        &built_system_prompt(builder)
            .await
            .expect("a mock-provider agent builds without credentials"),
    );
}

#[tokio::test]
async fn test_template_variable_workflow() {
    let loader = TemplateLoader::new();

    let template = loader
        .load_template("templates/customer_support.yaml")
        .await
        .expect("Failed to load the customer support template");
    let mut values = std::collections::HashMap::new();
    values.insert(
        "company_name".to_string(),
        serde_json::Value::String("Test Corp".to_string()),
    );
    values.insert(
        "tone".to_string(),
        serde_json::Value::String("friendly".to_string()),
    );

    let builder = template
        .instantiate_with_variables(Some(values))
        .await
        .expect("Failed to instantiate with variables");

    // The given values and the default for supported_languages are filled in.
    let prompt = built_with_test_key(builder)
        .await
        .expect("the template builds with its entity memory")
        .snapshot_settings()
        .system_prompt
        .expect("the built agent has a system prompt");
    assert_eq!(
        prompt.lines().next(),
        Some(
            "You are a customer support agent for Test Corp. Your tone is friendly. You help customers in English and operate within stated SLAs."
        ),
        "the first prompt line with every variable filled in"
    );
}

#[tokio::test]
async fn test_template_fork_workflow() {
    let mut registry = TemplateRegistry::new();
    registry.add_template_dir("templates");
    registry
        .load_templates()
        .await
        .expect("Failed to load templates");

    let forked = registry
        .fork_template(
            "rag_research_agent:2.0.0",
            Some("My Custom Template".to_string()),
            Some("2.0.0".to_string()),
        )
        .expect("Failed to fork");

    assert_eq!(forked.name, "My Custom Template");
    assert_eq!(forked.version, "2.0.0");

    // The fork keeps the original's configuration and builds.
    let builder = forked
        .instantiate_with_variables(sample_template_variables(&forked))
        .await
        .expect("Failed to instantiate forked template");
    assert_rag_prompt(
        &built_system_prompt(builder)
            .await
            .expect("a mock-provider agent builds without credentials"),
    );
}

#[tokio::test]
async fn test_registry_categories_workflow() {
    let mut registry = TemplateRegistry::new();
    registry.add_template_dir("templates");
    registry
        .load_templates()
        .await
        .expect("Failed to load templates");

    // Get categories
    let categories = registry.get_categories();

    // If categories exist, search by category
    if !categories.is_empty() {
        use caliche::templates::TemplateSearchFilters;
        let filters = TemplateSearchFilters {
            category: Some(categories[0].clone()),
            ..Default::default()
        };
        let results = registry.search(&filters);
        // Should find templates in that category
        let _ = results.len(); // Verify function works
    }
}

#[tokio::test]
async fn test_registry_tags_workflow() {
    let mut registry = TemplateRegistry::new();
    registry.add_template_dir("templates");
    registry
        .load_templates()
        .await
        .expect("Failed to load templates");

    // Get all tags
    let tags = registry.get_all_tags();

    // If tags exist, search by tags
    if !tags.is_empty() {
        use caliche::templates::TemplateSearchFilters;
        let filters = TemplateSearchFilters {
            tags: Some(vec![tags[0].clone()]),
            ..Default::default()
        };
        let results = registry.search(&filters);
        // Should find templates with that tag
        let _ = results.len(); // Verify function works
    }
}

/// A value for each required string variable of `template`.
fn required_values(
    template: &caliche::templates::AgentTemplate,
) -> std::collections::HashMap<String, serde_json::Value> {
    let Some(variables) = &template.variables else {
        return std::collections::HashMap::new();
    };
    variables
        .variables
        .iter()
        .filter(|(_, definition)| {
            matches!(
                definition,
                VariableDefinition::String {
                    required: Some(true),
                    ..
                }
            )
        })
        .map(|(name, _)| (name.clone(), json!("Test")))
        .collect()
}

/// The words a template's system prompt sets in backticks.
fn backticked(prompt: &str) -> impl Iterator<Item = &str> {
    prompt.split('`').skip(1).step_by(2)
}

#[tokio::test]
async fn every_tool_a_bundled_prompt_names_is_one_its_template_registers() {
    use caliche::agent::tools::BuiltInTool;
    use caliche::agent::tools::names::{
        TOOL_REQUEST_ALIASES, TOOL_SQL_EXECUTION, TOOL_SQL_GENERATION, registered_names,
    };
    let mut registry = TemplateRegistry::new();
    registry.add_template_dir("templates");
    registry
        .load_templates()
        .await
        .expect("Failed to load templates");

    // Each template's prompt and the names its tools register under: its
    // tool list with each requested name mapped to those names, plus the
    // SQL tools when it configures them.
    let templates: Vec<(String, String, Vec<String>)> = registry
        .list()
        .into_iter()
        .map(|template| {
            let mut registers: Vec<String> = template
                .config
                .tools
                .iter()
                .flatten()
                .flat_map(|requested| registered_names(requested))
                .map(str::to_owned)
                .collect();
            if template.config.sql_tools.is_some() {
                registers.extend(
                    [TOOL_SQL_GENERATION, TOOL_SQL_EXECUTION]
                        .into_iter()
                        .flat_map(registered_names)
                        .map(str::to_owned),
                );
            }
            let prompt = template.config.system_prompt.clone().unwrap_or_default();
            (template.id(), prompt, registers)
        })
        .collect();

    // A backticked word names a tool when a tool list can request it or
    // some bundled template's tools register under it.
    let is_alias = |word: &str| TOOL_REQUEST_ALIASES.iter().any(|(alias, _)| *alias == word);
    let names_a_tool = |word: &str| {
        is_alias(word)
            || BuiltInTool::try_from_str(word).is_some()
            || templates
                .iter()
                .any(|(_, _, registers)| registers.iter().any(|name| name == word))
    };
    let mut not_registered: Vec<String> = templates
        .iter()
        .flat_map(|(id, prompt, registers)| {
            backticked(prompt)
                .filter(|word| {
                    names_a_tool(word)
                        && (is_alias(word) || !registers.iter().any(|name| name == word))
                })
                .map(move |word| format!("{id}: {word}"))
        })
        .collect();
    not_registered.sort();
    not_registered.dedup();
    assert_eq!(
        not_registered,
        Vec::<String>::new(),
        "tools a bundled prompt names that are not a name its template's tools register under"
    );
}

#[tokio::test]
async fn every_bundled_template_builds_an_agent() {
    let mut registry = TemplateRegistry::new();
    registry.add_template_dir("templates");
    registry
        .load_templates()
        .await
        .expect("Failed to load templates");
    let templates = registry.list();
    assert_eq!(templates.len(), 31, "the bundled templates");

    let mut with_sql_tools = Vec::new();
    let mut failures = Vec::new();
    for template in templates {
        let mut template = (*template).clone();
        // SQL tools connect to a live Postgres and index its schema through
        // the embedding provider while the agent builds, so this offline
        // test builds the rest of such a template without them.
        if template.config.sql_tools.take().is_some() {
            with_sql_tools.push(template.id());
        }
        let builder = template
            .instantiate_with_variables(Some(required_values(&template)))
            .await
            .expect("each bundled template instantiates");
        if let Err(err) = built_with_test_key(builder).await {
            failures.push(format!("{}: {err:#}", template.id()));
        }
    }
    with_sql_tools.sort();
    assert_eq!(
        with_sql_tools,
        ["data_analyst_enhanced:2.0.0", "sql_query_agent:2.0.0"],
        "the templates built without their SQL tools"
    );
    failures.sort();
    assert_eq!(
        failures,
        Vec::<String>::new(),
        "templates that fail to build"
    );
}
