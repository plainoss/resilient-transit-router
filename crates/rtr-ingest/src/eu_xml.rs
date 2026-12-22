//! EU XML feed parser stubs (`NeTEx`, `SIRI`, `VDV-454`, `Darwin`, `IRIS`).
//!
//! **Deferred to Stage 6.** Kept behind `feature = "eu-xml"` so the edge
//! binary never links XML parsers.

use rtr_core::{OpenLicense, OpenPayload};

/// Placeholder descriptor for a future EU XML feed parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EuXmlFeedSpec {
    pub name: String,
    pub license: OpenLicense,
}

/// Stage 6 stub — wraps parsed output in [`OpenPayload`] once implemented.
pub fn parse_eu_xml_stub(spec: &EuXmlFeedSpec) -> OpenPayload<Vec<u8>> {
    OpenPayload::new(spec.license, Vec::new())
}
