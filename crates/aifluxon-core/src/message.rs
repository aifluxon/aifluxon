use crate::artifact::ArtifactRef;
use crate::ids::ToolInvocationId;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use std::borrow::Cow;
use uuid::Uuid;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ImageContent {
    pub artifact: ArtifactRef,
    pub mime_type: String,
}

impl ImageContent {
    /// Creates provider-ready image content from a data URL, external URL, or
    /// provider file id. Hosts retain ownership of local files and must resolve
    /// them before they cross the provider boundary.
    pub fn new(reference: impl Into<ArtifactRef>, mime_type: impl Into<String>) -> Self {
        Self {
            artifact: reference.into(),
            mime_type: mime_type.into(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ToolCall {
    #[serde(with = "tool_invocation_id_serde")]
    pub id: ToolInvocationId,
    pub name: String,
    pub arguments: Value,
    /// Provider-native call id from Chat Completions `tool_calls[].id` or
    /// Responses `function_call.call_id`. Used on the wire; `id` stays canonical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_call_id: Option<String>,
}

impl ToolCall {
    pub fn wire_call_id_cow(&self) -> Cow<'_, str> {
        match self
            .provider_call_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            Some(id) => Cow::Borrowed(id),
            None => Cow::Owned(self.id.hyphenated()),
        }
    }

    pub fn wire_call_id(&self) -> String {
        self.wire_call_id_cow().into_owned()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentPart {
    Text(String),
    Image(ImageContent),
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Message {
    pub role: MessageRole,
    pub content: Vec<ContentPart>,
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, with = "optional_tool_invocation_id_serde")]
    pub tool_call_id: Option<ToolInvocationId>,
    pub provider_state: Option<Value>,
}

mod tool_invocation_id_serde {
    use super::*;

    pub fn serialize<S>(id: &ToolInvocationId, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut buf = Uuid::encode_buffer();
        serializer.serialize_str(id.0.hyphenated().encode_lower(&mut buf))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<ToolInvocationId, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = Cow::<'de, str>::deserialize(deserializer)?;
        Uuid::parse_str(&raw)
            .map(ToolInvocationId)
            .map_err(serde::de::Error::custom)
    }
}

mod optional_tool_invocation_id_serde {
    use super::*;

    pub fn serialize<S>(id: &Option<ToolInvocationId>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match id {
            Some(id) => {
                let mut buf = Uuid::encode_buffer();
                serializer.serialize_some(id.0.hyphenated().encode_lower(&mut buf))
            }
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<ToolInvocationId>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Option::<Cow<'de, str>>::deserialize(deserializer)?
            .map(|raw| {
                Uuid::parse_str(&raw)
                    .map(ToolInvocationId)
                    .map_err(serde::de::Error::custom)
            })
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_message_round_trips_without_interpreting_provider_state() {
        let tool_call_id = ToolInvocationId::new();
        let message = Message {
            role: MessageRole::Assistant,
            content: vec![
                ContentPart::Text("inspect the artifact".to_string()),
                ContentPart::Image(ImageContent::new("artifact://run/output-1", "image/png")),
            ],
            tool_calls: vec![ToolCall {
                id: tool_call_id,
                name: "inspect".to_string(),
                arguments: json!({ "artifact": "artifact://run/output-1" }),
                provider_call_id: Some("call_inspect".to_string()),
            }],
            tool_call_id: Some(tool_call_id),
            provider_state: Some(json!({
                "provider_private_cursor": { "value": 42 },
            })),
        };

        let encoded = serde_json::to_value(&message).unwrap();
        let decoded: Message = serde_json::from_value(encoded).unwrap();

        assert_eq!(decoded, message);
    }
}
