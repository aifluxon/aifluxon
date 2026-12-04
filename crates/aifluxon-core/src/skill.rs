use crate::CapabilityId;
use serde::{Deserialize, Deserializer, Serialize};

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct SkillId(String);

impl<'de> Deserialize<'de> for SkillId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(raw).map_err(serde::de::Error::custom)
    }
}

impl SkillId {
    pub fn parse(value: impl Into<String>) -> Result<Self, SkillIdError> {
        let value = value.into();
        let bytes = value.as_bytes();
        if bytes.is_empty()
            || bytes.len() > 64
            || (!bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit())
            || !bytes
                .iter()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
            || value.ends_with('-')
            || value.contains("--")
        {
            return Err(SkillIdError);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("Skill identifiers must be 1-64 lowercase ASCII letters, digits, or single hyphens.")]
pub struct SkillIdError;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SkillManifest {
    pub id: SkillId,
    pub name: String,
    pub version: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct SkillContribution {
    pub instructions: Vec<String>,
    pub tools: Vec<String>,
    pub required_capabilities: Vec<CapabilityId>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_skill_ids_are_rejected_without_host_paths() {
        for invalid in ["", "Upper", "../escape", "double--dash", "ends-"] {
            assert!(SkillId::parse(invalid).is_err(), "{invalid}");
        }
        assert_eq!(
            SkillId::parse("data-analysis-2").unwrap().as_str(),
            "data-analysis-2"
        );
    }

    #[test]
    fn deserializing_skill_id_enforces_validation() {
        for invalid in [
            r#""""#,
            r#""Upper""#,
            r#""../escape""#,
            r#""double--dash""#,
            r#""ends-""#,
        ] {
            assert!(
                serde_json::from_str::<SkillId>(invalid).is_err(),
                "expected invalid SkillId JSON to fail: {invalid}"
            );
        }
        let valid: SkillId = serde_json::from_str(r#""data-analysis-2""#).unwrap();
        assert_eq!(valid.as_str(), "data-analysis-2");
    }
}
