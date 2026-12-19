//! Global MuJoCo / PhysX-style collision filtering (`contype` / `conaffinity`),
//! symmetric body-pair exclusions, and explicit per-pair contact overrides.
//!
//! # Filtering Precedence
//! For an ordered query `(body_a, body_b)` with masks `(mask_a, mask_b)`:
//! 1. **Self-collision**: if `body_a == body_b` and `disable_self_collisions` is true,
//!    collision is disabled ([`FilterReason::SelfPair`]).
//! 2. **Explicit exclude**: if canonical pair `(min(a, b), max(a, b))` appears in the
//!    symmetric exclusion set, collision is disabled ([`FilterReason::ExcludedPair`]).
//! 3. **Explicit pair override**: if canonical pair appears in the override table,
//!    collision is enabled with those override parameters even if bitmasks do not match
//!    ([`FilterReason::PairOverride`], mirroring MuJoCo `<pair>`).
//! 4. **Bitmask compatibility**: collision is enabled iff
//!    `(a.contype & b.conaffinity) != 0 || (b.contype & a.conaffinity) != 0`
//!    ([`FilterReason::BitmaskMatch`] / [`FilterReason::BitmaskMismatch`]).

use fg_math::SolRefImp;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[inline]
fn canonical_pair(body_a: u32, body_b: u32) -> (u32, u32) {
    if body_a <= body_b {
        (body_a, body_b)
    } else {
        (body_b, body_a)
    }
}

/// MuJoCo-compatible collision bitmask and visibility group assigned to a body or geom.
///
/// Two masks are compatible iff
/// `(a.contype & b.conaffinity) != 0 || (b.contype & a.conaffinity) != 0`.
/// The `group` field carries rendering / query categorization (matching MuJoCo's
/// `geom_group`) and does not restrict collision compatibility on its own.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CollisionGroupMask {
    /// Bitmask of collision types this entity belongs to.
    pub contype: u32,
    /// Bitmask of collision types this entity can collide against.
    pub conaffinity: u32,
    /// Optional categorization / rendering group (MuJoCo `group`, default `0`).
    pub group: i32,
}

impl Default for CollisionGroupMask {
    #[inline]
    fn default() -> Self {
        Self {
            contype: 1,
            conaffinity: 1,
            group: 0,
        }
    }
}

impl CollisionGroupMask {
    /// Construct a mask with explicit `contype`, `conaffinity`, and `group`.
    #[inline]
    pub const fn new(contype: u32, conaffinity: u32, group: i32) -> Self {
        Self {
            contype,
            conaffinity,
            group,
        }
    }

    /// Mask that collides with every non-empty mask (`u32::MAX`, `u32::MAX`, `0`).
    #[inline]
    pub const fn all() -> Self {
        Self {
            contype: u32::MAX,
            conaffinity: u32::MAX,
            group: 0,
        }
    }

    /// Mask that collides with nothing via bitmask matching (`0`, `0`, `0`).
    #[inline]
    pub const fn none() -> Self {
        Self {
            contype: 0,
            conaffinity: 0,
            group: 0,
        }
    }

    /// Return a copy with updated `group`.
    #[inline]
    pub const fn with_group(mut self, group: i32) -> Self {
        self.group = group;
        self
    }

    /// MuJoCo symmetric bitmask compatibility test:
    /// `(self.contype & other.conaffinity) != 0 || (other.contype & self.conaffinity) != 0`.
    #[inline]
    pub const fn is_compatible_with(self, other: Self) -> bool {
        (self.contype & other.conaffinity) != 0 || (other.contype & self.conaffinity) != 0
    }
}

/// Explicit per-pair contact override parameters (MuJoCo `<pair>` equivalent).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PairOverride {
    /// Contact dimensionality (`1` = frictionless, `3` = sliding, `4` = +torsional, `6` = +rolling).
    pub condim: Option<u8>,
    /// Override friction coefficients `[sliding, torsional, rolling]`.
    pub friction: Option<[f64; 3]>,
    /// Override MuJoCo `solref = [timeconst, dampratio]` or `[-stiffness, -damping]`.
    pub solref: Option<[f64; 2]>,
    /// Override MuJoCo `solimp = [dmin, dmax, width, midpoint, power]`.
    pub solimp: Option<[f64; 5]>,
    /// Override contact detection margin (m).
    pub margin: Option<f64>,
    /// Override solver activation gap (m).
    pub gap: Option<f64>,
}

impl PairOverride {
    /// Effective detection margin, falling back to `default_margin` if unspecified
    /// or non-finite.
    #[inline]
    pub fn effective_margin(&self, default_margin: f64) -> f64 {
        match self.margin {
            Some(m) if m.is_finite() => m.max(0.0),
            _ => default_margin,
        }
    }

    /// Effective solver gap, falling back to `default_gap` if unspecified or non-finite.
    #[inline]
    pub fn effective_gap(&self, default_gap: f64) -> f64 {
        match self.gap {
            Some(g) if g.is_finite() => g.max(0.0),
            _ => default_gap,
        }
    }

    /// Combine `solref` / `solimp` overrides into a [`SolRefImp`], using
    /// [`SolRefImp::default`] for whichever half is omitted. Returns `None` if
    /// neither `solref` nor `solimp` is set.
    #[inline]
    pub fn to_solref_imp(&self) -> Option<SolRefImp> {
        if self.solref.is_none() && self.solimp.is_none() {
            return None;
        }
        let mut s = SolRefImp::default();
        if let Some([tc, dr]) = self.solref {
            s.timeconst = tc;
            s.dampratio = dr;
        }
        if let Some([dmin, dmax, width, midpoint, power]) = self.solimp {
            s.dmin = dmin;
            s.dmax = dmax;
            s.width = width;
            s.midpoint = midpoint;
            s.power = power;
        }
        Some(s)
    }

    /// Returns `true` when all present numeric fields are finite and valid.
    pub fn is_valid(&self) -> bool {
        if let Some(cd) = self.condim {
            if !matches!(cd, 1 | 3 | 4 | 6) {
                return false;
            }
        }
        if let Some(f) = self.friction {
            if f.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return false;
            }
        }
        if let Some(sr) = self.solref {
            if sr.iter().any(|v| !v.is_finite()) {
                return false;
            }
        }
        if let Some(si) = self.solimp {
            if si.iter().any(|v| !v.is_finite()) {
                return false;
            }
        }
        if let Some(m) = self.margin {
            if !m.is_finite() || m < 0.0 {
                return false;
            }
        }
        if let Some(g) = self.gap {
            if !g.is_finite() || g < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Explanation for a [`FilterDecision`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FilterReason {
    /// Disabled because `body_a == body_b` and self-collision is disabled.
    SelfPair,
    /// Disabled by an explicit symmetric `(body_a, body_b)` exclusion.
    ExcludedPair,
    /// Enabled by an explicit symmetric pair override entry.
    PairOverride,
    /// Enabled because `(a.contype & b.conaffinity) != 0 || (b.contype & a.conaffinity) != 0`.
    BitmaskMatch,
    /// Disabled because neither cross-bitmask intersection is non-zero.
    BitmaskMismatch,
}

/// Result of evaluating collision filtering for a pair of bodies.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilterDecision {
    /// Whether narrowphase collision detection should execute for this pair.
    pub collides: bool,
    /// Rule that produced this decision.
    pub reason: FilterReason,
    /// Explicit per-pair parameter override when present.
    pub override_params: Option<PairOverride>,
}

impl FilterDecision {
    #[inline]
    pub const fn allow(reason: FilterReason, override_params: Option<PairOverride>) -> Self {
        Self {
            collides: true,
            reason,
            override_params,
        }
    }

    #[inline]
    pub const fn block(reason: FilterReason) -> Self {
        Self {
            collides: false,
            reason,
            override_params: None,
        }
    }
}

/// Global collision filter storing per-body masks, symmetric exclusion pairs,
/// and symmetric explicit pair override parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CollisionFilter {
    /// Per-body masks; bodies not present use [`CollisionGroupMask::default`].
    body_masks: HashMap<u32, CollisionGroupMask>,
    /// Canonical symmetric exclude set `(min(a, b), max(a, b))`.
    excluded_pairs: HashSet<(u32, u32)>,
    /// Canonical symmetric override map `(min(a, b), max(a, b)) -> PairOverride`.
    pair_overrides: HashMap<(u32, u32), PairOverride>,
    /// When `true` (default), `body_a == body_b` pairs are always rejected.
    pub disable_self_collisions: bool,
}

impl Default for CollisionFilter {
    fn default() -> Self {
        Self {
            body_masks: HashMap::new(),
            excluded_pairs: HashSet::new(),
            pair_overrides: HashMap::new(),
            disable_self_collisions: true,
        }
    }
}

impl CollisionFilter {
    /// Create an empty collision filter with self-collisions disabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Remove all masks, exclusions, and overrides while keeping `disable_self_collisions`.
    pub fn clear(&mut self) {
        self.body_masks.clear();
        self.excluded_pairs.clear();
        self.pair_overrides.clear();
    }

    /// Register or replace the [`CollisionGroupMask`] for `body_id`.
    #[inline]
    pub fn set_mask(&mut self, body_id: u32, mask: CollisionGroupMask) {
        self.body_masks.insert(body_id, mask);
    }

    /// Return the registered mask for `body_id`, or [`CollisionGroupMask::default`] if unset.
    #[inline]
    pub fn mask_of(&self, body_id: u32) -> CollisionGroupMask {
        self.body_masks.get(&body_id).copied().unwrap_or_default()
    }

    /// Symmetrically exclude `(body_a, body_b)` from collision detection.
    #[inline]
    pub fn exclude_pair(&mut self, body_a: u32, body_b: u32) {
        self.excluded_pairs.insert(canonical_pair(body_a, body_b));
    }

    /// Symmetrically exclude consecutive pairs along an articulated body chain.
    pub fn exclude_chain_adjacent(&mut self, body_ids: &[u32]) {
        for win in body_ids.windows(2) {
            self.exclude_pair(win[0], win[1]);
        }
    }

    /// Remove a symmetric exclusion if present; returns `true` if it existed.
    #[inline]
    pub fn remove_exclude(&mut self, body_a: u32, body_b: u32) -> bool {
        self.excluded_pairs.remove(&canonical_pair(body_a, body_b))
    }

    /// Check whether `(body_a, body_b)` is in the symmetric exclusion set.
    #[inline]
    pub fn is_excluded(&self, body_a: u32, body_b: u32) -> bool {
        self.excluded_pairs
            .contains(&canonical_pair(body_a, body_b))
    }

    /// Insert or replace an explicit symmetric [`PairOverride`] for `(body_a, body_b)`.
    #[inline]
    pub fn set_pair_override(&mut self, body_a: u32, body_b: u32, params: PairOverride) {
        self.pair_overrides
            .insert(canonical_pair(body_a, body_b), params);
    }

    /// Remove a symmetric pair override if present.
    #[inline]
    pub fn remove_pair_override(&mut self, body_a: u32, body_b: u32) -> Option<PairOverride> {
        self.pair_overrides.remove(&canonical_pair(body_a, body_b))
    }

    /// Look up the symmetric pair override for `(body_a, body_b)`.
    #[inline]
    pub fn pair_override(&self, body_a: u32, body_b: u32) -> Option<&PairOverride> {
        self.pair_overrides.get(&canonical_pair(body_a, body_b))
    }

    /// Number of symmetric exclusion entries.
    #[inline]
    pub fn num_excludes(&self) -> usize {
        self.excluded_pairs.len()
    }

    /// Number of explicit pair override entries.
    #[inline]
    pub fn num_overrides(&self) -> usize {
        self.pair_overrides.len()
    }

    /// Iterate over all canonical excluded pairs `(a, b)` with `a <= b`.
    #[inline]
    pub fn excluded_pairs(&self) -> impl Iterator<Item = &(u32, u32)> {
        self.excluded_pairs.iter()
    }

    /// Iterate over all canonical pair overrides `(&(a, b), &PairOverride)`.
    #[inline]
    pub fn pair_overrides(&self) -> impl Iterator<Item = (&(u32, u32), &PairOverride)> {
        self.pair_overrides.iter()
    }

    /// Evaluate filtering for `(body_a, body_b)` using registered masks
    /// (defaulting to [`CollisionGroupMask::default`] for unregistered bodies).
    #[inline]
    pub fn evaluate(&self, body_a: u32, body_b: u32) -> FilterDecision {
        let mask_a = self.mask_of(body_a);
        let mask_b = self.mask_of(body_b);
        self.evaluate_with_masks(body_a, mask_a, body_b, mask_b)
    }

    /// Evaluate filtering for `(body_a, body_b)` using caller-supplied masks
    /// (avoids mask hash lookups on hot broadphase loops).
    #[inline]
    pub fn evaluate_with_masks(
        &self,
        body_a: u32,
        mask_a: CollisionGroupMask,
        body_b: u32,
        mask_b: CollisionGroupMask,
    ) -> FilterDecision {
        if self.disable_self_collisions && body_a == body_b {
            return FilterDecision::block(FilterReason::SelfPair);
        }
        let key = canonical_pair(body_a, body_b);
        if self.excluded_pairs.contains(&key) {
            return FilterDecision::block(FilterReason::ExcludedPair);
        }
        if let Some(&ov) = self.pair_overrides.get(&key) {
            return FilterDecision::allow(FilterReason::PairOverride, Some(ov));
        }
        if mask_a.is_compatible_with(mask_b) {
            FilterDecision::allow(FilterReason::BitmaskMatch, None)
        } else {
            FilterDecision::block(FilterReason::BitmaskMismatch)
        }
    }

    /// Filter a slice of candidate `(body_a, body_b)` pairs, returning all allowed
    /// pairs paired with their [`FilterDecision`].
    pub fn filter_pairs(&self, pairs: &[(u32, u32)]) -> Vec<(u32, u32, FilterDecision)> {
        let mut out = Vec::with_capacity(pairs.len());
        for &(a, b) in pairs {
            let decision = self.evaluate(a, b);
            if decision.collides {
                out.push((a, b, decision));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bitmask_compatibility_mujoco_semantics() {
        let default_m = CollisionGroupMask::default();
        assert_eq!(default_m.contype, 1);
        assert_eq!(default_m.conaffinity, 1);
        assert_eq!(default_m.group, 0);
        assert!(default_m.is_compatible_with(default_m));

        // Asymmetric one-way match (MuJoCo OR semantics): A hits B via B.contype & A.conaffinity
        let a = CollisionGroupMask::new(0b0001, 0b0010, 1);
        let b = CollisionGroupMask::new(0b0010, 0b0000, 2);
        assert!(a.is_compatible_with(b));
        assert!(b.is_compatible_with(a));

        // Disjoint masks never match (even in same group!)
        let c = CollisionGroupMask::new(0b0100, 0b0100, 1);
        assert!(!a.is_compatible_with(c));
        assert!(!c.is_compatible_with(a));

        // Zero mask collides with nothing via bitmask
        let z = CollisionGroupMask::none();
        assert!(!z.is_compatible_with(CollisionGroupMask::all()));
        assert!(!CollisionGroupMask::all().is_compatible_with(z));

        // Different visibility groups still collide if bitmasks match
        let g0 = CollisionGroupMask::new(0b1000, 0b0000, 0);
        let g5 = CollisionGroupMask::new(0b0000, 0b1000, 5);
        assert!(g0.is_compatible_with(g5));
    }

    #[test]
    fn test_symmetric_excludes_and_chain_adjacent() {
        let mut filter = CollisionFilter::new();
        filter.exclude_pair(7, 3);
        assert!(filter.is_excluded(3, 7));
        assert!(filter.is_excluded(7, 3));
        assert_eq!(filter.num_excludes(), 1);

        let d1 = filter.evaluate(3, 7);
        let d2 = filter.evaluate(7, 3);
        assert!(!d1.collides && d1.reason == FilterReason::ExcludedPair);
        assert!(!d2.collides && d2.reason == FilterReason::ExcludedPair);

        // Self pair blocked by default
        let ds = filter.evaluate(5, 5);
        assert!(!ds.collides && ds.reason == FilterReason::SelfPair);
        filter.disable_self_collisions = false;
        assert!(filter.evaluate(5, 5).collides);

        // Chain adjacent helper
        filter.exclude_chain_adjacent(&[10, 11, 12, 13]);
        assert!(filter.is_excluded(10, 11));
        assert!(filter.is_excluded(12, 11));
        assert!(filter.is_excluded(12, 13));
        assert!(!filter.is_excluded(10, 12));
        assert!(filter.evaluate(10, 12).collides);

        assert!(filter.remove_exclude(3, 7));
        assert!(!filter.remove_exclude(7, 3));
        assert!(filter.evaluate(3, 7).collides);
    }

    #[test]
    fn test_pair_overrides_precedence_and_params() {
        let mut filter = CollisionFilter::new();
        // Put bodies 1 and 2 in disjoint bitmask layers
        filter.set_mask(1, CollisionGroupMask::new(0b0001, 0b0001, 0));
        filter.set_mask(2, CollisionGroupMask::new(0b0010, 0b0010, 0));
        let dm = filter.evaluate(1, 2);
        assert!(!dm.collides && dm.reason == FilterReason::BitmaskMismatch);

        let ov = PairOverride {
            condim: Some(6),
            friction: Some([0.85, 0.02, 0.005]),
            solref: Some([0.015, 1.0]),
            solimp: Some([0.92, 0.98, 0.002, 0.5, 2.0]),
            margin: Some(0.004),
            gap: Some(0.001),
        };
        assert!(ov.is_valid());
        filter.set_pair_override(2, 1, ov);
        assert_eq!(filter.num_overrides(), 1);

        // Symmetric lookup & override forces collision despite bitmask mismatch
        let d_ab = filter.evaluate(1, 2);
        let d_ba = filter.evaluate(2, 1);
        assert!(d_ab.collides && d_ab.reason == FilterReason::PairOverride);
        assert_eq!(d_ab.override_params, Some(ov));
        assert_eq!(d_ba.override_params, Some(ov));
        assert!((ov.effective_margin(0.01) - 0.004).abs() < 1e-15);
        assert!((ov.effective_gap(0.0) - 0.001).abs() < 1e-15);

        let sr = ov.to_solref_imp().unwrap();
        assert!((sr.timeconst - 0.015).abs() < 1e-15);
        assert!((sr.dmax - 0.98).abs() < 1e-15);

        // Explicit exclude takes precedence over override
        filter.exclude_pair(1, 2);
        let dex = filter.evaluate(1, 2);
        assert!(!dex.collides && dex.reason == FilterReason::ExcludedPair);
        assert!(dex.override_params.is_none());

        // Invalid override rejected by is_valid
        let bad = PairOverride {
            condim: Some(5),
            ..PairOverride::default()
        };
        assert!(!bad.is_valid());
        let bad_nan = PairOverride {
            margin: Some(f64::NAN),
            ..PairOverride::default()
        };
        assert!(!bad_nan.is_valid());
        assert!((bad_nan.effective_margin(0.02) - 0.02).abs() < 1e-15);

        // Batch filtering
        filter.remove_exclude(1, 2);
        filter.set_mask(3, CollisionGroupMask::new(0b0001, 0b0001, 0));
        let kept = filter.filter_pairs(&[(1, 1), (1, 2), (1, 3), (2, 3)]);
        assert_eq!(kept.len(), 2);
        assert_eq!((kept[0].0, kept[0].1), (1, 2));
        assert_eq!((kept[1].0, kept[1].1), (1, 3));
    }
}
