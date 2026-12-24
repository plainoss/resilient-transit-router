use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{Result, RtrError};

/// Reserved license tag for non-open, commercial-restricted datasets
/// (e.g. DB OpenBoards). Rejected by [`OpenLicense`] and [`OpenPayload`].
pub const COMMERCIAL_GATED_TAG: &str = "commercial_gated";

/// Open-license lattice ordered strictly by Share-Alike obligation:
/// `CcBySa4 (3) > Odbl1 (2) > CcBy4 (1) > Cc0 (0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum OpenLicense {
    Cc0 = 0,
    CcBy4 = 1,
    Odbl1 = 2,
    CcBySa4 = 3,
}

impl OpenLicense {
    /// Parses a canonical open license tag. Rejects `commercial_gated` and unknown tags.
    pub fn from_tag(tag: &str) -> Result<Self> {
        let norm = tag.trim().to_ascii_lowercase();
        match norm.as_str() {
            "cc0" => Ok(Self::Cc0),
            "cc_by_4" => Ok(Self::CcBy4),
            "odbl_1" => Ok(Self::Odbl1),
            "cc_by_sa_4" => Ok(Self::CcBySa4),
            COMMERCIAL_GATED_TAG => Err(RtrError::InvalidLicense {
                tag: tag.to_string(),
                reason: "commercial_gated data must use GatedPayload<T>, never OpenPayload<T>"
                    .to_string(),
            }),
            _ => Err(RtrError::InvalidLicense {
                tag: tag.to_string(),
                reason: "expected one of: cc0, cc_by_4, odbl_1, cc_by_sa_4".to_string(),
            }),
        }
    }

    pub const fn as_tag(self) -> &'static str {
        match self {
            Self::Cc0 => "cc0",
            Self::CcBy4 => "cc_by_4",
            Self::Odbl1 => "odbl_1",
            Self::CcBySa4 => "cc_by_sa_4",
        }
    }

    /// Lattice join: promotes to the stricter Share-Alike license obligation.
    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }

    pub const fn requires_share_alike(self) -> bool {
        matches!(self, Self::Odbl1 | Self::CcBySa4)
    }
}

impl fmt::Display for OpenLicense {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_tag())
    }
}

/// Payload guaranteed to carry a valid open license tag.
///
/// Fields are private so callers cannot downgrade `license` or smuggle a
/// [`GatedPayload`] into Silver archiving, cross-border stitching, or releases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenPayload<T> {
    license: OpenLicense,
    inner: T,
}

impl<T> OpenPayload<T> {
    pub const fn new(license: OpenLicense, inner: T) -> Self {
        Self { license, inner }
    }

    pub fn from_tag(tag: &str, inner: T) -> Result<Self> {
        let license = OpenLicense::from_tag(tag)?;
        Ok(Self { license, inner })
    }

    pub const fn license(&self) -> OpenLicense {
        self.license
    }

    pub const fn inner(&self) -> &T {
        &self.inner
    }

    pub fn into_inner(self) -> T {
        self.inner
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> OpenPayload<U> {
        OpenPayload {
            license: self.license,
            inner: f(self.inner),
        }
    }

    /// Combines two open payloads, promoting the resulting license via [`OpenLicense::merge`].
    pub fn merge<U, V>(
        self,
        other: OpenPayload<U>,
        combine: impl FnOnce(T, U) -> V,
    ) -> OpenPayload<V> {
        OpenPayload {
            license: self.license.merge(other.license),
            inner: combine(self.inner, other.inner),
        }
    }
}

/// Payload carrying commercial-restricted data (e.g. DB OpenBoards).
///
/// Intentionally provides **no** conversion (`From`, `Into`, `TryInto`), no
/// `into_inner()`, and no `map()` so callers cannot unwrap `T` and launder it
/// into [`OpenPayload::new`]. Callers such as `write_gated(&GatedPayload<T>)`
/// borrow via [`Self::inner`].
///
/// ```compile_fail
/// use rtr_core::{GatedPayload, OpenLicense, OpenPayload};
/// let g = GatedPayload::new_commercial_gated("restricted");
/// let _laundered = OpenPayload::new(OpenLicense::CcBy4, g.into_inner());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedPayload<T> {
    inner: T,
}

impl<T> GatedPayload<T> {
    pub const fn new_commercial_gated(inner: T) -> Self {
        Self { inner }
    }

    pub const fn license_tag(&self) -> &'static str {
        COMMERCIAL_GATED_TAG
    }

    pub const fn inner(&self) -> &T {
        &self.inner
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn open_license_lattice_promotes_share_alike() {
        assert!(OpenLicense::Cc0 < OpenLicense::CcBy4);
        assert!(OpenLicense::CcBy4 < OpenLicense::Odbl1);
        assert!(OpenLicense::Odbl1 < OpenLicense::CcBySa4);

        assert_eq!(OpenLicense::Cc0.merge(OpenLicense::Cc0), OpenLicense::Cc0);
        assert_eq!(
            OpenLicense::Cc0.merge(OpenLicense::CcBy4),
            OpenLicense::CcBy4
        );
        assert_eq!(
            OpenLicense::CcBy4.merge(OpenLicense::Cc0),
            OpenLicense::CcBy4
        );
        assert_eq!(
            OpenLicense::Cc0.merge(OpenLicense::Odbl1),
            OpenLicense::Odbl1
        );
        assert_eq!(
            OpenLicense::Cc0.merge(OpenLicense::CcBySa4),
            OpenLicense::CcBySa4
        );
        assert_eq!(
            OpenLicense::CcBy4.merge(OpenLicense::CcBy4),
            OpenLicense::CcBy4
        );
        assert_eq!(
            OpenLicense::CcBy4.merge(OpenLicense::Odbl1),
            OpenLicense::Odbl1
        );
        assert_eq!(
            OpenLicense::Odbl1.merge(OpenLicense::CcBy4),
            OpenLicense::Odbl1
        );
        assert_eq!(
            OpenLicense::Odbl1.merge(OpenLicense::CcBySa4),
            OpenLicense::CcBySa4
        );
        assert_eq!(
            OpenLicense::CcBySa4.merge(OpenLicense::CcBy4),
            OpenLicense::CcBySa4
        );
        assert!(!OpenLicense::Cc0.requires_share_alike());
        assert!(!OpenLicense::CcBy4.requires_share_alike());
        assert!(OpenLicense::Odbl1.requires_share_alike());
        assert!(OpenLicense::CcBySa4.requires_share_alike());
    }

    #[test]
    fn open_license_cc0_tags_and_serialization() {
        assert_eq!(OpenLicense::from_tag("cc0").unwrap(), OpenLicense::Cc0);
        assert_eq!(OpenLicense::from_tag("CC0").unwrap(), OpenLicense::Cc0);
        assert_eq!(OpenLicense::from_tag(" cc0 ").unwrap(), OpenLicense::Cc0);
        assert_eq!(OpenLicense::Cc0.as_tag(), "cc0");
        assert_eq!(OpenLicense::Cc0.to_string(), "cc0");

        let json = serde_json::to_string(&OpenLicense::Cc0).unwrap();
        assert_eq!(json, "\"Cc0\"");
        let parsed: OpenLicense = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, OpenLicense::Cc0);

        let payload = OpenPayload::from_tag("cc0", 7u32).unwrap();
        assert_eq!(payload.license(), OpenLicense::Cc0);
        let promoted = payload.merge(OpenPayload::new(OpenLicense::CcBy4, 3u32), |a, b| a + b);
        assert_eq!(promoted.license(), OpenLicense::CcBy4);
        assert_eq!(*promoted.inner(), 10);
    }

    #[test]
    fn open_payload_merges_and_rejects_gated_tag() {
        let a = OpenPayload::from_tag("cc_by_4", 10u32).unwrap();
        let b = OpenPayload::from_tag("cc_by_sa_4", 32u32).unwrap();
        let merged = a.merge(b, |x, y| x + y);
        assert_eq!(merged.license(), OpenLicense::CcBySa4);
        assert_eq!(*merged.inner(), 42);

        let err = OpenPayload::from_tag("commercial_gated", "secret");
        assert!(matches!(err, Err(RtrError::InvalidLicense { .. })));
        assert!(OpenPayload::from_tag("proprietary", "x").is_err());
    }

    #[test]
    fn gated_payload_preserves_tag() {
        let g = GatedPayload::new_commercial_gated("openboards_row");
        assert_eq!(g.license_tag(), COMMERCIAL_GATED_TAG);
        assert_eq!(*g.inner(), "openboards_row");
    }
}
