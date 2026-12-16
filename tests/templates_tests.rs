//! Comprehensive tests for enhanced template system

use caliche::templates::variables::TemplateVariables;
use caliche::templates::{
    AgentTemplate, TemplateConfig, TemplateLoader, TemplateRegistry, TemplateSearchFilters,
    TemplateValidator,
};
use std::collections::HashMap;

#[tokio::test]
async fn test_template_loading() {
    let loader = TemplateLoader::new();
    let template = loader
        .load_template("templates/rag_agent.yaml")
        .await
        .expect("Failed to load template");

    // Template name may vary, just check it's not empty
    assert!(!template.name.is_empty());
    assert!(!template.version.is_empty());
    assert!(!template.description.is_empty());
}

#[tokio::test]
async fn test_template_validation() {
    let loader = TemplateLoader::new();
    let template = loader
        .load_template("templates/rag_agent.yaml")
        .await
        .expect("Failed to load template");

    let validator = TemplateValidator::new();
    validator
        .validate(&template)
        .expect("Template should be valid");
}

#[tokio::test]
async fn test_template_variables() {
    let mut vars = TemplateVariables::new();
    vars.variables.insert(
        "company_name".to_string(),
        caliche::templates::variables::VariableDefinition::String {
            default: Some("Acme Corp".to_string()),
            required: Some(true),
            description: Some("Company name".to_string()),
            pattern: None,
        },
    );

    let mut values = HashMap::new();
    values.insert(
        "company_name".to_string(),
        serde_json::Value::String("Test Company".to_string()),
    );

    vars.validate(&values).expect("Should validate");
    vars.apply_defaults(&mut values);
    assert_eq!(values["company_name"].as_str().unwrap(), "Test Company");
}

#[tokio::test]
async fn test_template_registry_search() {
    let mut registry = TemplateRegistry::new();
    registry.add_template_dir("templates");
    registry
        .load_templates()
        .await
        .expect("Failed to load templates");

    // Search by query
    let filters = TemplateSearchFilters {
        query: Some("rag".to_string()),
        ..Default::default()
    };
    let results = registry.search(&filters);
    assert!(!results.is_empty());

    // Search by category
    let filters = TemplateSearchFilters {
        category: Some("customer-service".to_string()),
        ..Default::default()
    };
    let _results = registry.search(&filters);
    // May be empty if no templates have this category

    // Get categories
    let categories = registry.get_categories();
    assert_eq!(
        categories,
        [
            "content",
            "customer-service",
            "data-analysis",
            "data-engineering",
            "devops",
            "education",
            "engineering",
            "finance",
            "healthcare",
            "hr",
            "legal",
            "marketing",
            "productivity",
            "research",
            "sales",
            "security",
            "translation",
        ],
        "every bundled template category, sorted and without duplicates"
    );
}

#[tokio::test]
#[ignore = "requires OPENAI_API_KEY"]
async fn test_template_instantiation() {
    let loader = TemplateLoader::new();
    let template = loader
        .load_template("templates/rag_agent.yaml")
        .await
        .expect("Failed to load template");

    // Test instantiation without variables
    let builder = template.instantiate().await.expect("Failed to instantiate");
    assert!(builder.build().await.is_ok());
}

#[tokio::test]
#[ignore = "requires OPENAI_API_KEY"]
async fn test_template_instantiation_with_variables() {
    let mut template = AgentTemplate {
        name: "Test Template".to_string(),
        version: "1.0.0".to_string(),
        description: "Test".to_string(),
        author: None,
        tags: vec![],
        category: None,
        config: TemplateConfig {
            provider: "openai".to_string(),
            model: None,
            system_prompt: Some("Hello {name}".to_string()),
            tools: None,
            memory: None,
            #[cfg(feature = "tools-rag")]
            vector_backend: None,
            sql_tools: None,
        },
        variables: None,
        examples: None,
        dependencies: None,
        cost_profile: None,
        file_path: None,
        usage_stats: None,
    };

    // Add variables
    let mut vars = TemplateVariables::new();
    vars.variables.insert(
        "name".to_string(),
        caliche::templates::variables::VariableDefinition::String {
            default: Some("World".to_string()),
            required: Some(false),
            description: None,
            pattern: None,
        },
    );
    template.variables = Some(vars);

    let mut values = HashMap::new();
    values.insert(
        "name".to_string(),
        serde_json::Value::String("Rust".to_string()),
    );

    let builder = template
        .instantiate_with_variables(Some(values))
        .await
        .expect("Failed to instantiate with variables");

    // Builder should have interpolated the variable
    assert!(builder.build().await.is_ok());
}

#[tokio::test]
async fn test_template_fork() {
    let mut registry = TemplateRegistry::new();
    registry.add_template_dir("templates");
    registry
        .load_templates()
        .await
        .expect("Failed to load templates");

    if let Some(template) = registry.list().first() {
        let forked = registry
            .fork_template(&template.id(), Some("Forked Template".to_string()), None)
            .expect("Failed to fork template");

        assert_eq!(forked.name, "Forked Template");
        assert_eq!(forked.version, template.version);
    }
}

#[tokio::test]
async fn test_template_examples() {
    let loader = TemplateLoader::new();
    let template = loader
        .load_template("templates/customer_support.yaml")
        .await
        .expect("Failed to load template");

    if let Some(examples) = &template.examples {
        assert!(!examples.is_empty());
        for example in examples {
            assert!(!example.input.is_empty());
        }
    }
}

#[tokio::test]
async fn test_template_cost_profile() {
    let loader = TemplateLoader::new();
    let template = loader
        .load_template("templates/customer_support.yaml")
        .await
        .expect("Failed to load template");

    if let Some(cost_profile) = &template.cost_profile {
        assert!(
            cost_profile.estimated_tokens_per_request.is_some()
                || cost_profile.estimated_cost_per_1k_requests.is_some()
        );
    }
}

/// A template whose tool list names a tool that does not exist is refused
/// when it is instantiated, with an error that names the template and each
/// such tool. Known names pass in any ASCII case.
#[tokio::test]
async fn a_template_naming_an_unknown_tool_is_refused() {
    let template = AgentTemplate {
        name: "Typo Tools".to_string(),
        version: "1.0.0".to_string(),
        description: "Test".to_string(),
        author: None,
        tags: vec![],
        category: None,
        config: TemplateConfig {
            provider: "openai".to_string(),
            model: None,
            system_prompt: None,
            tools: Some(
                ["fs", "calculater", "WEB_FETCH", "shell", "fss"]
                    .map(String::from)
                    .to_vec(),
            ),
            memory: None,
            #[cfg(feature = "tools-rag")]
            vector_backend: None,
            sql_tools: None,
        },
        variables: None,
        examples: None,
        dependencies: None,
        cost_profile: None,
        file_path: None,
        usage_stats: None,
    };

    let error = template
        .instantiate()
        .await
        .err()
        .map(|error| error.to_string());

    assert_eq!(
        error.as_deref(),
        Some("template typo_tools:1.0.0 names tools that do not exist: calculater, fss")
    );
}
