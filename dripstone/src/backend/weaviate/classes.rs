//! Which Weaviate class holds the chunks of a namespace.
//!
//! Each namespace has a class of its own, see [`ClassNames::own`]. Earlier
//! versions made a class name of only the letters and digits of a namespace,
//! see [`ClassNames::old`], so several namespaces could get the same class.
//! Such a class stays in use while it holds the chunks of one namespace.

use super::client::WeaviateEmbeddingBackend;
use super::convert::generate_weaviate_uuid;
use crate::backend::chunk_envelope::doc_id_from_envelope;
use crate::backend::http::is_missing;
use crate::errors::DripstoneError;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};
use uuid::Uuid;

/// Separates the prefix from the namespace. Old names have no `_` after the
/// prefix.
const MARK: &str = "_ns_";

/// The longest class name Weaviate takes.
const MAX_CLASS_NAME: usize = 255;

/// The IDs read at once from a class.
const PAGE: usize = 1000;

/// The objects copied at once, with their vectors.
const COPY_PAGE: usize = 100;

const DESCRIPTION: &str = "Dripstone embedding class for namespace: ";

/// The description that names the namespace a class was created for.
pub(crate) fn description(namespace: &str) -> String {
    format!("{DESCRIPTION}{namespace}")
}

/// The names of the classes with one prefix.
#[derive(Debug)]
pub(crate) struct ClassNames {
    /// Starts with an upper-case letter, as Weaviate wants it.
    prefix: String,
}

impl ClassNames {
    pub(crate) fn new(prefix: &str) -> Self {
        Self {
            prefix: capitalized(prefix),
        }
    }

    /// The class of `namespace` alone.
    ///
    /// Weaviate takes ASCII letters, digits and `_`, and refuses two names that
    /// differ only in case. Lower-case letters and digits stay as they are, and
    /// every other byte becomes `_` and two hex digits.
    ///
    /// # Errors
    ///
    /// Returns an error when the name is longer than Weaviate allows.
    pub(crate) fn own(&self, namespace: &str) -> Result<String, DripstoneError> {
        let mut class = format!("{}{MARK}", self.prefix);
        for byte in namespace.bytes() {
            if byte.is_ascii_lowercase() || byte.is_ascii_digit() {
                class.push(char::from(byte));
            } else {
                class.push_str(&format!("_{byte:02x}"));
            }
        }
        if class.len() > MAX_CLASS_NAME {
            return Err(DripstoneError::Misconfiguration(format!(
                "the namespace \"{namespace}\" is too long for Weaviate: its class name has {} \
                 characters, and {MAX_CLASS_NAME} are allowed",
                class.len()
            )));
        }
        Ok(class)
    }

    /// The class that earlier versions used for `namespace`: the prefix and the
    /// letters and digits of the namespace in camel case.
    pub(crate) fn old(&self, namespace: &str) -> String {
        if namespace.trim().is_empty() {
            return format!("{}Default", self.prefix);
        }
        let words = namespace.split(|c: char| !c.is_alphanumeric());
        let camel_case: String = words
            .map(|word| capitalized(&word.to_lowercase()))
            .collect();
        format!("{}{camel_case}", self.prefix)
    }

    /// The namespaces of the classes in a Weaviate schema.
    pub(crate) fn namespaces(&self, classes: &[Value]) -> Vec<String> {
        let namespaces: BTreeSet<String> = classes
            .iter()
            .filter_map(|class| {
                let name = class.get("class")?.as_str()?.strip_prefix(&self.prefix)?;
                if let Some(encoded) = name.strip_prefix(MARK) {
                    return decoded(encoded);
                }
                // The class belongs to a longer prefix.
                if !name.chars().all(char::is_alphanumeric) {
                    return None;
                }
                let created_for = class
                    .get("description")
                    .and_then(Value::as_str)
                    .and_then(|text| text.strip_prefix(DESCRIPTION));
                Some(created_for.map_or_else(|| snake_case(name), str::to_string))
            })
            .collect();
        namespaces.into_iter().collect()
    }
}

/// `word` with an upper-case first letter.
fn capitalized(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().collect::<String>() + chars.as_str()
    })
}

/// The namespace in a name made by [`ClassNames::own`].
fn decoded(encoded: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(encoded.len());
    let mut rest = encoded;
    while let Some(first) = rest.bytes().next() {
        if first == b'_' {
            bytes.push(u8::from_str_radix(rest.get(1..3)?, 16).ok()?);
            rest = &rest[3..];
        } else {
            bytes.push(first);
            rest = rest.get(1..)?;
        }
    }
    String::from_utf8(bytes).ok()
}

fn snake_case(name: &str) -> String {
    let mut namespace = String::new();
    for c in name.chars() {
        if c.is_uppercase() && !namespace.is_empty() {
            namespace.push('_');
        }
        namespace.extend(c.to_lowercase());
    }
    namespace
}

/// The chunks of a namespace that
/// [`copy_shared_class`](super::WeaviateBackend::copy_shared_class) found in
/// the shared class, all of which are now in the class of the namespace too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopiedNamespace {
    pub namespace: String,
    pub class: String,
    pub chunks: usize,
}

/// Whether a class has or had an object: the first one adds this property.
fn has_objects(schema: &Value) -> bool {
    schema
        .get("properties")
        .and_then(Value::as_array)
        .is_some_and(|all| all.iter().any(|property| property["name"] == "record_id"))
}

/// Whose chunks a class holds.
#[derive(Default)]
struct Contents {
    of_namespace: bool,
    of_others: bool,
}

impl WeaviateEmbeddingBackend {
    /// The class that holds the chunks of `namespace`, or `None` if there is
    /// no class for it yet.
    ///
    /// # Errors
    ///
    /// Returns an error when an old class holds chunks of several namespaces.
    pub(crate) async fn existing_class(
        &self,
        namespace: &str,
    ) -> Result<Option<String>, DripstoneError> {
        let cached = self.classes.lock().get(namespace).cloned();
        if let Some(class) = cached {
            if self.schema(&class).await?.is_some() {
                return Ok(Some(class));
            }
            self.classes.lock().remove(namespace);
        }
        let found = self.find_class(namespace).await?;
        if let Some(class) = &found {
            self.classes
                .lock()
                .insert(namespace.to_string(), class.clone());
        }
        Ok(found)
    }

    /// Delete the class of `namespace` and every chunk in it.
    pub(crate) async fn delete_class(&self, namespace: &str) -> Result<(), DripstoneError> {
        self.classes.lock().remove(namespace);
        // An earlier version can have written to the class since it was found.
        let Some(class) = self.find_class(namespace).await? else {
            return Ok(());
        };
        let response = match self.http.delete(&format!("/v1/schema/{class}")).await {
            Err(error) if is_missing(&error) => return Ok(()),
            response => response?,
        };
        let status = response.status();
        if !status.is_success() && status != reqwest::StatusCode::NOT_FOUND {
            let body = response.text().await.unwrap_or_default();
            return Err(DripstoneError::storage(format!(
                "weaviate delete namespace failed: status {status} body {body}"
            )));
        }
        Ok(())
    }

    async fn find_class(&self, namespace: &str) -> Result<Option<String>, DripstoneError> {
        // A name that is too long is an error only when the class is needed.
        let own = match self.names.own(namespace) {
            Ok(class) => self.schema(&class).await?.map(|_| class),
            Err(_) => None,
        };
        let old = self.names.old(namespace);
        let Some(schema) = self.schema(&old).await? else {
            return Ok(own);
        };
        match (self.contents(&old, &schema, namespace).await?, own) {
            (
                Contents {
                    of_namespace: true,
                    of_others: true,
                },
                _,
            ) => Err(DripstoneError::storage(format!(
                "the Weaviate class {old} holds chunks of \"{namespace}\" and of at least one \
                 other namespace, because an earlier version gave them the same class. Nothing \
                 was changed. Copy each namespace to a class of its own with \
                 `WeaviateBackend::copy_shared_class`, then delete {old}"
            ))),
            (
                Contents {
                    of_namespace: true, ..
                },
                Some(own),
            ) => Err(DripstoneError::storage(format!(
                "the chunks of \"{namespace}\" are in two Weaviate classes, {old} and {own}, \
                 because an earlier version wrote to {old}. Nothing was changed. Delete the \
                 class that you do not need"
            ))),
            (
                Contents {
                    of_namespace: true, ..
                },
                None,
            ) => Ok(Some(old)),
            // An empty class belongs to the namespace it was created for.
            (
                Contents {
                    of_others: false, ..
                },
                None,
            ) if schema.get("description").and_then(Value::as_str)
                == Some(description(namespace).as_str()) =>
            {
                Ok(Some(old))
            }
            (_, own) => Ok(own),
        }
    }

    /// The schema of `class`, or `None` if there is no such class.
    async fn schema(&self, class: &str) -> Result<Option<Value>, DripstoneError> {
        // Weaviate has no class with another name.
        if !class.is_ascii() {
            return Ok(None);
        }
        let response = match self.http.get(&format!("/v1/schema/{class}")).await {
            Err(error) if is_missing(&error) => return Ok(None),
            response => response?,
        };
        let status = response.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(DripstoneError::storage(format!(
                "failed to check weaviate class {class}: status {status}"
            )));
        }
        Ok(Some(response.json().await.map_err(DripstoneError::from)?))
    }

    /// Read whose chunks the old class `class` holds. The ID of an object is
    /// made from its namespace and record ID, so it tells.
    async fn contents(
        &self,
        class: &str,
        schema: &Value,
        namespace: &str,
    ) -> Result<Contents, DripstoneError> {
        let mut contents = Contents::default();
        if !has_objects(schema) {
            return Ok(contents);
        }
        let mut after = None;
        loop {
            let page = self.id_page(class, after).await?;
            for (id, record) in &page {
                let is_own = generate_weaviate_uuid(namespace, record) == *id;
                contents.of_namespace |= is_own;
                contents.of_others |= !is_own;
            }
            after = page.last().map(|(id, _)| *id);
            let is_shared = contents.of_namespace && contents.of_others;
            if page.len() < PAGE || is_shared {
                return Ok(contents);
            }
        }
    }

    /// The `fields` and IDs of the objects in `class` that follow `after`, in
    /// the order of the IDs.
    async fn page(
        &self,
        class: &str,
        fields: &str,
        after: Option<Uuid>,
    ) -> Result<Vec<Value>, DripstoneError> {
        let after = after.map_or_else(String::new, |id| format!(", after: \"{id}\""));
        let query = format!(
            "{{ Get {{ {class}(limit: {PAGE}{after}) {{ {fields} _additional {{ id }} }} }} }}"
        );
        self.get_query(&query, class).await
    }

    /// The record IDs of the chunks of `doc_id`. The document ID is in a JSON
    /// text, which Weaviate cannot search for an exact value, so this reads the
    /// metadata of all chunks in the namespace.
    pub(crate) async fn records_of_document(
        &self,
        namespace: &str,
        doc_id: &str,
    ) -> Result<Vec<String>, DripstoneError> {
        let mut records = Vec::new();
        let Some(class) = self.existing_class(namespace).await? else {
            return Ok(records);
        };
        if !self.schema(&class).await?.as_ref().is_some_and(has_objects) {
            return Ok(records);
        }
        let mut after = None;
        loop {
            let page = self.page(&class, "record_id metadata", after).await?;
            for object in &page {
                let metadata = object.get("metadata").and_then(Value::as_str);
                let envelope: Option<Value> =
                    metadata.and_then(|text| serde_json::from_str(text).ok());
                let is_of_document =
                    envelope.as_ref().and_then(doc_id_from_envelope) == Some(doc_id);
                if is_of_document && let Some(record) = object["record_id"].as_str() {
                    records.push(record.to_string());
                }
            }
            match page.last() {
                Some(last) if page.len() == PAGE => {
                    after = Some(object_id(last.pointer("/_additional/id"))?);
                }
                _ => return Ok(records),
            }
        }
    }

    /// The object and record IDs in `class` that follow `after`, in the order
    /// of the object IDs. An object of another program has no record ID.
    async fn id_page(
        &self,
        class: &str,
        after: Option<Uuid>,
    ) -> Result<Vec<(Uuid, String)>, DripstoneError> {
        let objects = self.page(class, "record_id", after).await?;
        objects
            .iter()
            .map(|object| {
                let record = object.get("record_id").and_then(Value::as_str);
                let id = object_id(object.pointer("/_additional/id"))?;
                Ok((id, record.unwrap_or_default().to_string()))
            })
            .collect()
    }

    /// The object and record IDs in `class`; none if there is no such class.
    async fn all_ids(&self, class: &str) -> Result<Vec<(Uuid, String)>, DripstoneError> {
        let mut ids = Vec::new();
        if !self.schema(class).await?.as_ref().is_some_and(has_objects) {
            return Ok(ids);
        }
        loop {
            let page = self.id_page(class, ids.last().map(|(id, _)| *id)).await?;
            let is_last = page.len() < PAGE;
            ids.extend(page);
            if is_last {
                return Ok(ids);
            }
        }
    }

    /// See [`WeaviateBackend::copy_shared_class`](super::WeaviateBackend::copy_shared_class).
    pub(crate) async fn copy_shared_class(
        &self,
        namespaces: &[&str],
    ) -> Result<Vec<CopiedNamespace>, DripstoneError> {
        let olds: BTreeSet<String> = namespaces.iter().map(|name| self.names.old(name)).collect();
        let mut olds = olds.into_iter();
        let (Some(old), None) = (olds.next(), olds.next()) else {
            return Err(DripstoneError::Misconfiguration(format!(
                "earlier versions did not give one Weaviate class to the namespaces {namespaces:?}"
            )));
        };
        let owned = self.owned_ids(&old, namespaces).await?;
        let mut targets = HashMap::new();
        for (namespace, ids) in &owned {
            let class = self.names.own(namespace)?;
            if self.schema(&class).await?.is_none() {
                self.create_class(namespace, &class).await?;
            }
            // A chunk that is there already can be newer.
            let present: HashSet<Uuid> = self
                .all_ids(&class)
                .await?
                .into_iter()
                .map(|o| o.0)
                .collect();
            let missing = ids.iter().filter(|id| !present.contains(id));
            targets.extend(missing.map(|id| (*id, class.clone())));
        }
        self.copy_objects(&old, &targets).await?;

        let mut copied = Vec::new();
        for (namespace, ids) in owned {
            let class = self.names.own(namespace)?;
            let present: HashSet<Uuid> = self
                .all_ids(&class)
                .await?
                .into_iter()
                .map(|o| o.0)
                .collect();
            let found = ids.iter().filter(|id| present.contains(id)).count();
            if found != ids.len() {
                return Err(DripstoneError::storage(format!(
                    "{old} has {} chunks of \"{namespace}\", and only {found} of them are in \
                     {class}. {old} was not changed. Do not delete it, and copy again",
                    ids.len()
                )));
            }
            copied.push(CopiedNamespace {
                namespace: namespace.to_string(),
                class,
                chunks: found,
            });
        }
        Ok(copied)
    }

    /// The IDs of the objects in `class` for each of `namespaces`.
    async fn owned_ids<'a>(
        &self,
        class: &str,
        namespaces: &[&'a str],
    ) -> Result<Vec<(&'a str, Vec<Uuid>)>, DripstoneError> {
        let mut owned: Vec<(&str, Vec<Uuid>)> =
            namespaces.iter().map(|name| (*name, Vec::new())).collect();
        let mut others = 0_usize;
        for (id, record) in self.all_ids(class).await? {
            let owner = owned
                .iter_mut()
                .find(|(namespace, _)| generate_weaviate_uuid(namespace, &record) == id);
            match owner {
                Some((_, ids)) => ids.push(id),
                None => others += 1,
            }
        }
        if others > 0 {
            return Err(DripstoneError::storage(format!(
                "{others} objects of the Weaviate class {class} are of none of the namespaces \
                 {namespaces:?}. Nothing was copied. Name every namespace of the class"
            )));
        }
        Ok(owned)
    }

    /// Copy the objects in `targets` from `class` to the class given there,
    /// with their vectors.
    async fn copy_objects(
        &self,
        class: &str,
        targets: &HashMap<Uuid, String>,
    ) -> Result<(), DripstoneError> {
        let mut left = targets.len();
        let mut after = String::new();
        while left > 0 {
            let path = format!("/v1/objects?class={class}&limit={COPY_PAGE}&include=vector{after}");
            let mut body: Value = self
                .http
                .get(&path)
                .await?
                .error_for_status()
                .map_err(DripstoneError::from)?
                .json()
                .await
                .map_err(DripstoneError::from)?;
            let page = match body.get_mut("objects").map(Value::take) {
                Some(Value::Array(page)) if !page.is_empty() => page,
                _ => return Ok(()),
            };
            let mut copies = Vec::new();
            for object in &page {
                let id = object_id(object.get("id"))?;
                after = format!("&after={id}");
                if let Some(target) = targets.get(&id) {
                    copies.push(json!({
                        "class": target,
                        "id": object["id"],
                        "properties": object["properties"],
                        "vector": object["vector"],
                    }));
                }
            }
            if !copies.is_empty() {
                self.put_objects(&copies).await?;
            }
            left = left.saturating_sub(copies.len());
        }
        Ok(())
    }
}

fn object_id(id: Option<&Value>) -> Result<Uuid, DripstoneError> {
    id.and_then(Value::as_str)
        .and_then(|id| Uuid::parse_str(id).ok())
        .ok_or_else(|| DripstoneError::storage("weaviate object without an ID"))
}

#[cfg(test)]
mod tests {
    use super::{ClassNames, CopiedNamespace, PAGE, description};
    use crate::backend::fake_http;
    use crate::backend::weaviate::convert::generate_weaviate_uuid;
    use crate::backend::weaviate::{WeaviateBackend, WeaviateBackendOptions};
    use crate::core::{Chunk, SearchQuery};
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

    /// Three namespaces that had one class, `Dripstone_User1`.
    const ALIKE: [&str; 3] = ["user-1", "user_1", "User 1"];

    #[derive(Default)]
    struct Class {
        description: Value,
        objects: Vec<Value>,
    }

    impl Class {
        /// The first `limit` objects after the ID `after`.
        fn page(&self, after: Option<&str>, limit: Option<usize>) -> Vec<&Value> {
            let mut objects: Vec<&Value> = self.objects.iter().collect();
            objects.sort_by_key(|object| text(&object["id"]));
            objects.retain(|object| after.is_none_or(|after| text(&object["id"]).as_str() > after));
            objects.truncate(limit.unwrap_or(usize::MAX));
            objects
        }
    }

    /// A fake Weaviate that keeps classes and their objects.
    #[derive(Clone, Default)]
    struct Fake(Arc<Mutex<BTreeMap<String, Class>>>);

    impl Fake {
        fn lock(&self) -> MutexGuard<'_, BTreeMap<String, Class>> {
            self.0.lock().unwrap_or_else(PoisonError::into_inner)
        }

        async fn backend(&self) -> Result<WeaviateBackend, DripstoneError> {
            self.refusing("nothing").await
        }

        /// A backend whose requests that start with `refused` get a 403.
        async fn refusing(&self, refused: &'static str) -> Result<WeaviateBackend, DripstoneError> {
            let fake = self.clone();
            let base_url =
                fake_http::start(Arc::new(move |method: &str, path: &str, body: &str| {
                    if format!("{method} {path}").starts_with(refused) {
                        return fake_http::FORBIDDEN;
                    }
                    fake.answer(
                        method,
                        path,
                        &serde_json::from_str(body).unwrap_or_default(),
                    )
                }))?;
            WeaviateBackend::with_options(WeaviateBackendOptions::new(base_url, 2)).await
        }

        /// A class as an earlier version left it: created for `created_for`,
        /// with one chunk of each of `owners`.
        fn add_old(&self, class: &str, created_for: &str, owners: &[&str]) {
            let objects = owners.iter().map(|namespace| {
                let record = format!("{namespace}#0");
                json!({
                    "id": generate_weaviate_uuid(namespace, &record).to_string(),
                    "properties": { "record_id": record, "metadata": "{}" },
                    "vector": [1.0, 0.0],
                })
            });
            let class_of = Class {
                description: json!(description(created_for)),
                objects: objects.collect(),
            };
            self.lock().insert(class.to_string(), class_of);
        }

        /// The name of each class and how many objects it has.
        fn classes(&self) -> Vec<(String, usize)> {
            let classes = self.lock();
            let sizes = classes.iter();
            sizes
                .map(|(name, class)| (name.clone(), class.objects.len()))
                .collect()
        }

        fn answer(&self, method: &str, path: &str, body: &Value) -> Value {
            let mut classes = self.lock();
            let (path, parameters) = path.split_once('?').unwrap_or((path, ""));
            let parameter = |name: &str| {
                let mut pairs = parameters
                    .split('&')
                    .filter_map(|pair| pair.split_once('='));
                pairs.find(|(key, _)| *key == name).map(|(_, value)| value)
            };
            let parts: Vec<&str> = path.split('/').skip(2).collect();
            let schema = |name: &str, class: &Class| {
                let properties = if class.objects.is_empty() {
                    json!([])
                } else {
                    json!([{ "name": "record_id" }])
                };
                json!({ "class": name, "description": class.description, "properties": properties })
            };
            match (method, parts.as_slice()) {
                ("GET", ["schema"]) => {
                    let all: Vec<Value> = classes.iter().map(|(n, c)| schema(n, c)).collect();
                    json!({ "classes": all })
                }
                ("GET", ["schema", name]) => {
                    classes.get(*name).map_or(Value::Null, |c| schema(name, c))
                }
                ("DELETE", ["schema", name]) => {
                    classes.remove(*name);
                    json!({})
                }
                ("POST", ["schema"]) => {
                    let class = Class {
                        description: body["description"].clone(),
                        objects: Vec::new(),
                    };
                    classes.insert(text(&body["class"]), class);
                    json!({})
                }
                ("POST", ["batch", "objects"]) => {
                    let sent = body["objects"].as_array().cloned().unwrap_or_default();
                    for object in &sent {
                        let refused = format!("refuses writes to {}", text(&object["class"]));
                        if classes.contains_key(&refused) {
                            continue;
                        }
                        let class = classes.entry(text(&object["class"])).or_default();
                        class.objects.retain(|old| old["id"] != object["id"]);
                        class.objects.push(object.clone());
                    }
                    json!(vec![
                        json!({ "result": { "status": "SUCCESS" } });
                        sent.len()
                    ])
                }
                ("GET", ["objects"]) => {
                    let limit = parameter("limit").and_then(|limit| limit.parse().ok());
                    let class = parameter("class").and_then(|name| classes.get(name));
                    let page = class.map(|class| class.page(parameter("after"), limit));
                    json!({ "objects": page.unwrap_or_default() })
                }
                (method, ["objects", name, id]) => {
                    let Some(class) = classes.get_mut(*name) else {
                        return Value::Null;
                    };
                    let found = class.objects.iter().position(|object| object["id"] == **id);
                    match found {
                        Some(at) if method == "DELETE" => class.objects.remove(at),
                        Some(at) => class.objects[at].clone(),
                        None => Value::Null,
                    }
                }
                ("POST", ["graphql"]) => query(&classes, &text(&body["query"])),
                _ => json!({}),
            }
        }
    }

    fn text(value: &Value) -> String {
        value.as_str().unwrap_or_default().to_string()
    }

    /// Answer a `Get` or `Aggregate` query for one class.
    fn query(classes: &BTreeMap<String, Class>, query: &str) -> Value {
        let mut words = query.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        let after = words.clone().skip_while(|word| *word != "after");
        let after = after.skip(1).find(|word| !word.is_empty());
        let limit = words.clone().skip_while(|word| *word != "limit");
        let limit = limit.skip(1).find_map(|word| word.parse().ok());
        let mut names = words.by_ref().filter(|word| !word.is_empty());
        let (kind, name) = (names.next(), names.next().unwrap_or_default());
        let Some(class) = classes.get(name) else {
            return json!({ "errors": [format!("no class {name}")] });
        };
        if kind == Some("Aggregate") {
            let count = json!([{ "meta": { "count": class.objects.len() } }]);
            return json!({ "data": { "Aggregate": { name: count } } });
        }
        let found: Vec<Value> = class
            .page(after, limit)
            .into_iter()
            .map(|object| {
                json!({
                    "record_id": object["properties"]["record_id"],
                    "metadata": object["properties"]["metadata"],
                    "_additional": { "id": object["id"], "vector": object["vector"], "distance": 0.0 },
                })
            })
            .collect();
        json!({ "data": { "Get": { name: found } } })
    }

    fn chunk(namespace: &str) -> Chunk {
        let vector = vec![1.0, 0.0];
        let namespace = Some(namespace.to_string());
        Chunk::new("doc", 0, "text", vector, 0, 4, 1, json!({}), namespace)
    }

    /// How many chunks a search, a list and a count find in `namespace`.
    async fn found(
        backend: &WeaviateBackend,
        namespace: &str,
    ) -> Result<[usize; 3], DripstoneError> {
        let query = SearchQuery::new(vec![1.0, 0.0])
            .namespace(namespace)
            .limit(9);
        Ok([
            backend.search(&query).await?.len(),
            backend.list(Some(namespace), None).await?.len(),
            backend.count(Some(namespace)).await?,
        ])
    }

    #[test]
    fn a_name_is_valid_and_leads_back_to_its_namespace() -> Result<(), DripstoneError> {
        let names = ClassNames::new("docs");
        assert_eq!(names.own("user-1")?, "Docs_ns_user_2d1");
        assert_eq!(names.own("user_1")?, "Docs_ns_user_5f1");
        assert_eq!(names.own("User 1")?, "Docs_ns__55ser_201");
        assert_eq!(names.own("é")?, "Docs_ns__c3_a9");
        assert_eq!(names.own("")?, "Docs_ns_");
        for namespace in ["user-1", "user_1", "User 1", "é", ""] {
            let class = json!({ "class": names.own(namespace)? });
            assert_eq!(names.namespaces(&[class]), [namespace]);
        }
        let error = names.own(&"a".repeat(248)).err().map(|e| e.to_string());
        assert!(error.is_some_and(|error| error.contains("has 256 characters")));
        Ok(())
    }

    #[test]
    fn an_old_name_is_the_one_of_earlier_versions() {
        let names = ClassNames::new("Dripstone_");
        for namespace in ALIKE {
            assert_eq!(names.old(namespace), "Dripstone_User1");
        }
        assert_eq!(names.old("team:docsV2"), "Dripstone_TeamDocsv2");
        assert_eq!(names.old(" "), "Dripstone_Default");
        assert_eq!(ClassNames::new("élan").old("docs"), "ÉlanDocs");
        let classes = [
            json!({ "class": "Dripstone_User1", "description": description("user-1") }),
            json!({ "class": "Dripstone_TeamDocs" }),
            json!({ "class": "Dripstone_other_ns_a" }),
            json!({ "class": "Else" }),
        ];
        assert_eq!(names.namespaces(&classes), ["team_docs", "user-1"]);
    }

    #[tokio::test]
    async fn deleting_a_namespace_leaves_the_ones_that_look_alike() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        let backend = fake.backend().await?;
        backend.upsert(&ALIKE.map(chunk)).await?;
        for namespace in ALIKE {
            assert_eq!(found(&backend, namespace).await?, [1, 1, 1]);
        }
        assert_eq!(backend.namespaces().await?, ["User 1", "user-1", "user_1"]);

        backend.delete_namespace("user-1").await?;
        assert_eq!(found(&backend, "user-1").await?, [0, 0, 0]);
        for namespace in ["user_1", "User 1"] {
            assert_eq!(found(&backend, namespace).await?, [1, 1, 1]);
            let chunk = backend.get("doc#0", Some(namespace)).await?;
            assert_eq!(chunk.map(|chunk| chunk.id).as_deref(), Some("doc#0"));
        }
        Ok(())
    }

    #[tokio::test]
    async fn an_old_class_of_one_namespace_stays_in_use() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        // The class was created for a namespace that has no chunks any more.
        fake.add_old("Dripstone_User1", "user_1", &["user-1"]);
        let backend = fake.backend().await?;
        assert_eq!(found(&backend, "user-1").await?, [1, 1, 1]);
        backend.upsert(&[chunk("user-1")]).await?;
        assert_eq!(fake.classes(), [("Dripstone_User1".to_string(), 2)]);

        // Another namespace gets a class of its own.
        assert_eq!(found(&backend, "user_1").await?, [0, 0, 0]);
        backend.upsert(&[chunk("user_1")]).await?;
        backend.delete_namespace("user_1").await?;
        assert_eq!(fake.classes(), [("Dripstone_User1".to_string(), 2)]);

        backend.delete_namespace("user-1").await?;
        assert_eq!(fake.classes(), []);
        Ok(())
    }

    #[tokio::test]
    async fn an_empty_old_class_belongs_to_its_first_namespace() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        fake.add_old("Dripstone_User1", "user-1", &[]);
        let backend = fake.backend().await?;
        // One after the other: the class is still empty for the first of them.
        backend.upsert(&[chunk("user_1")]).await?;
        backend.upsert(&[chunk("user-1")]).await?;
        assert_eq!(
            fake.classes(),
            [
                ("Dripstone_User1".to_string(), 1),
                ("Dripstone__ns_user_5f1".to_string(), 1)
            ]
        );
        assert_eq!(found(&backend, "user-1").await?, [1, 1, 1]);
        Ok(())
    }

    #[tokio::test]
    async fn a_shared_old_class_is_refused_and_not_changed() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        fake.add_old("Dripstone_User1", "user-1", &["user-1", "user_1"]);
        let backend = fake.backend().await?;
        for namespace in ["user-1", "user_1"] {
            let query = SearchQuery::new(vec![1.0, 0.0]).namespace(namespace);
            let name = Some(namespace);
            let errors = [
                backend.search(&query).await.err(),
                backend.list(name, None).await.err(),
                backend.count(name).await.err(),
                backend.get("doc#0", name).await.err(),
                backend.upsert(&[chunk(namespace)]).await.err(),
                backend.delete("doc#0", name).await.err(),
                backend.delete_document("doc", name).await.err(),
                backend.delete_namespace(namespace).await.err(),
            ];
            for error in errors {
                let error = error.map(|error| error.to_string()).unwrap_or_default();
                let expected = format!(
                    "the Weaviate class Dripstone_User1 holds chunks of \"{namespace}\" and of at \
                     least one other namespace"
                );
                assert!(error.contains(&expected), "{error}");
            }
        }
        assert_eq!(fake.classes(), [("Dripstone_User1".to_string(), 2)]);
        // It does not stop a namespace that has no chunks in it.
        backend.upsert(&[chunk("User 1")]).await?;
        assert_eq!(found(&backend, "User 1").await?, [1, 1, 1]);
        Ok(())
    }

    /// An earlier version still runs and writes to the old class.
    #[tokio::test]
    async fn a_class_that_became_shared_is_not_deleted() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        fake.add_old("Dripstone_User1", "user-1", &["user-1"]);
        let backend = fake.backend().await?;
        assert_eq!(backend.count(Some("user-1")).await?, 1);
        fake.add_old("Dripstone_User1", "user-1", &["user-1", "user_1"]);
        assert!(backend.delete_namespace("user-1").await.is_err());
        assert_eq!(fake.classes(), [("Dripstone_User1".to_string(), 2)]);
        Ok(())
    }

    #[tokio::test]
    async fn a_namespace_in_two_classes_is_refused() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        fake.backend().await?.upsert(&[chunk("user-1")]).await?;
        fake.add_old("Dripstone_User1", "user-1", &["user-1"]);
        let error = fake.backend().await?.count(Some("user-1")).await.err();
        let error = error.map(|error| error.to_string()).unwrap_or_default();
        let expected = "in two Weaviate classes, Dripstone_User1 and Dripstone__ns_user_2d1";
        assert!(error.contains(expected), "{error}");
        Ok(())
    }

    /// The one chunk of the other namespace can be anywhere in the class.
    #[tokio::test]
    async fn an_old_class_is_read_to_its_end() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        fake.add_old("Dripstone_User1", "user-1", &["user-1"]);
        let last = json!({
            "id": "ffffffff-ffff-5fff-bfff-ffffffffffff",
            "properties": { "record_id": "x#0", "metadata": "{}" },
        });
        if let Some(class) = fake.lock().get_mut("Dripstone_User1") {
            class.objects.extend((0..PAGE).map(|i| {
                let record = format!("doc-{i}#0");
                let id = generate_weaviate_uuid("user-1", &record).to_string();
                json!({ "id": id, "properties": { "record_id": record } })
            }));
            class.objects.push(last);
        }
        let error = fake.backend().await?.count(Some("user-1")).await.err();
        assert!(error.is_some_and(|error| error.to_string().contains("other namespace")));
        Ok(())
    }

    fn copied(namespace: &str, class: &str, chunks: usize) -> CopiedNamespace {
        CopiedNamespace {
            namespace: namespace.to_string(),
            class: class.to_string(),
            chunks,
        }
    }

    #[tokio::test]
    async fn a_shared_class_is_copied_with_its_vectors() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        fake.add_old("Dripstone_User1", "user-1", &["user-1", "user_1"]);
        if let Some(class) = fake.lock().get_mut("Dripstone_User1") {
            // More than one page.
            class.objects.extend((0..250).map(|i| {
                let record = format!("doc-{i}#0");
                json!({
                    "id": generate_weaviate_uuid("user-1", &record).to_string(),
                    "properties": { "record_id": record, "metadata": "{}" },
                    "vector": [0.25, 0.5],
                })
            }));
        }
        let backend = fake.backend().await?;
        let expected = [
            copied("user-1", "Dripstone__ns_user_2d1", 251),
            copied("user_1", "Dripstone__ns_user_5f1", 1),
        ];
        // A second copy finds everything there.
        for _ in 0..2 {
            let result = backend.copy_shared_class(&["user-1", "user_1"]).await?;
            assert_eq!(result, expected);
        }
        assert_eq!(
            fake.classes(),
            [
                ("Dripstone_User1".to_string(), 252),
                ("Dripstone__ns_user_2d1".to_string(), 251),
                ("Dripstone__ns_user_5f1".to_string(), 1),
            ]
        );
        // The old class is refused until it is deleted.
        assert!(backend.count(Some("user-1")).await.is_err());
        fake.lock().remove("Dripstone_User1");
        assert_eq!(backend.count(Some("user-1")).await?, 251);
        let chunk = backend.get("doc-249#0", Some("user-1")).await?;
        let vector = chunk.map(|chunk| chunk.vector.to_vec());
        assert_eq!(vector, Some(vec![0.25, 0.5]));
        Ok(())
    }

    #[tokio::test]
    async fn a_copy_must_name_every_namespace_of_the_class() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        fake.add_old("Dripstone_User1", "user-1", &ALIKE);
        let backend = fake.backend().await?;
        let error = backend.copy_shared_class(&["user-1", "user_1"]).await.err();
        let error = error.map(|error| error.to_string()).unwrap_or_default();
        assert!(
            error.contains("1 objects of the Weaviate class Dripstone_User1 are of none"),
            "{error}"
        );
        assert_eq!(fake.classes(), [("Dripstone_User1".to_string(), 3)]);
        assert!(
            backend
                .copy_shared_class(&["user-1", "team"])
                .await
                .is_err()
        );
        assert!(backend.copy_shared_class(&[]).await.is_err());
        Ok(())
    }

    /// A chunk that is already in the class of its namespace can be newer.
    #[tokio::test]
    async fn a_copy_keeps_the_chunks_that_are_there() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        let newer = json!({
            "id": generate_weaviate_uuid("user-1", "user-1#0").to_string(),
            "properties": { "record_id": "user-1#0", "metadata": "{}" },
            "vector": [0.0, 1.0],
        });
        fake.add_old("Dripstone__ns_user_2d1", "user-1", &[]);
        if let Some(class) = fake.lock().get_mut("Dripstone__ns_user_2d1") {
            class.objects.push(newer.clone());
        }
        fake.add_old("Dripstone_User1", "user-1", &["user-1", "user_1"]);
        let backend = fake.backend().await?;
        backend.copy_shared_class(&["user-1", "user_1"]).await?;
        let stored = fake.lock();
        let class = stored.get("Dripstone__ns_user_2d1");
        assert_eq!(class.map(|class| class.objects.clone()), Some(vec![newer]));
        Ok(())
    }

    /// The service answers a batch with success and stores only a part of it.
    #[tokio::test]
    async fn a_copy_that_lost_a_chunk_is_an_error() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        fake.add_old("Dripstone_User1", "user-1", &["user-1", "user_1"]);
        fake.lock().insert(
            "refuses writes to Dripstone__ns_user_5f1".to_string(),
            Class::default(),
        );
        let error = fake
            .backend()
            .await?
            .copy_shared_class(&["user-1", "user_1"])
            .await
            .err();
        let error = error.map(|error| error.to_string()).unwrap_or_default();
        assert!(
            error.contains("has 1 chunks of \"user_1\", and only 0 of them are in"),
            "{error}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_refused_request_is_not_a_missing_class() -> Result<(), DripstoneError> {
        let fake = Fake::default();
        let mut failed = Vec::new();
        for refused in ["GET /v1/schema/", "GET /v1/objects/", "DELETE /v1/schema/"] {
            fake.backend().await?.upsert(&[chunk("team")]).await?;
            let backend = fake.refusing(refused).await?;
            failed.push([
                backend.get("doc#0", Some("team")).await.is_err(),
                backend.delete_namespace("team").await.is_err(),
            ]);
        }
        assert_eq!(failed, [[true, true], [true, false], [false, true]]);
        Ok(())
    }

    #[tokio::test]
    async fn a_document_is_deleted_by_its_exact_id() -> Result<(), DripstoneError> {
        let backend = Fake::default().backend().await?;
        let quoted = "say \"a\" \\ b";
        let chunk = |(at, doc_id): (usize, &str)| {
            Chunk::new(doc_id, at, "text", vec![1.0, 0.0], 0, 4, 1, json!({}), None)
        };
        let others: Vec<Chunk> = (0..=PAGE).map(|at| chunk((at, "ab"))).collect();
        backend.upsert(&others).await?;
        let docs = [(0, "a*"), (1, "a*"), (0, quoted)];
        backend.upsert(&docs.map(chunk)).await?;
        assert_eq!(backend.delete_document("a*", None).await?, 2);
        assert_eq!(backend.delete_document(quoted, None).await?, 1);
        assert_eq!(backend.delete_document("a", None).await?, 0);
        assert_eq!(backend.count(None).await?, PAGE + 1);
        // More chunks than one page holds.
        assert_eq!(backend.delete_document("ab", None).await?, PAGE + 1);
        assert_eq!(backend.count(None).await?, 0);
        Ok(())
    }
}
