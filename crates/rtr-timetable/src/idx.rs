//! Dense `u32` index newtypes used by RAPTOR-style inner loops.
//!
//! Every entity in a [`crate::Timetable`] is addressed by a dense index
//! (`0..len`), with id maps on the timetable translating external string ids
//! (`StopId`, `TripId`, `RouteId`, `ClusterId`) to these indices.

use serde::{Deserialize, Serialize};

macro_rules! dense_idx {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub u32);

        impl $name {
            /// Returns the index as `usize` for slice addressing.
            #[inline]
            pub const fn idx(self) -> usize {
                self.0 as usize
            }

            /// Builds an index from a `usize`, returning `None` on `u32` overflow.
            #[inline]
            pub fn from_usize(i: usize) -> Option<Self> {
                u32::try_from(i).ok().map(Self)
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}#{}", stringify!($name), self.0)
            }
        }
    };
}

dense_idx!(
    /// Index of a [`crate::Stop`] (platform, station or node).
    StopIdx
);
dense_idx!(
    /// Index of a RAPTOR [`crate::Route`] (a FIFO stop pattern shared by trips).
    RouteIdx
);
dense_idx!(
    /// Index of a dated [`crate::Trip`] instance. Trips of one route are contiguous.
    TripIdx
);
dense_idx!(
    /// Index of a GTFS route ([`crate::Line`], e.g. `ICE 22`).
    LineIdx
);
dense_idx!(
    /// Index of a stop [`crate::Cluster`].
    ClusterIdx
);
dense_idx!(
    /// Index of a stay-seated [`crate::Block`].
    BlockIdx
);
dense_idx!(
    /// Index of a source feed ([`crate::FeedInfo`]).
    FeedIdx
);
dense_idx!(
    /// Index into the timetable's interned timezone table.
    TzIdx
);
