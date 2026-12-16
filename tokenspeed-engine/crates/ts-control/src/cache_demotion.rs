// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Deferred cache demotion: a request's `cache_demote_after_s`.
//!
//! An agent that hands its turn to a slow tool leaves its context idle in
//! the KV cache. A request carrying `cache_demote_after_s` asks the engine to
//! demote its cache owner's idle blocks -- the `demote_cache_groups` /
//! `demote_sessions` hint with `ended = false` -- once that many seconds
//! have passed since the owner's last running request ended. A new request
//! of the owner cancels the pending demotion, so an owner that comes back
//! sooner keeps its blocks at their recency. The delay of the request that
//! ends last applies; one without the field schedules nothing.
//!
//! The owner is the request's cache group when it names one, else its
//! session, as for cache ownership itself. Deadlines read this rank's clock,
//! so only an engine whose scheduler replica has one member admits the
//! field (`IngressLimits::deferred_demotion`): mirrored schedulers would
//! apply the same demotion in different rounds and diverge.

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

/// The longest `cache_demote_after_s` a request may ask for, in seconds.
pub const MAX_CACHE_DEMOTE_AFTER_S: f64 = 86_400.0;

/// Who owns a request's cached prefixes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum CacheOwner {
    /// Its `cache_group_id`.
    Group(String),
    /// Its `cache_session_id`.
    Session(String),
}

impl CacheOwner {
    /// The owner of a request with these IDs: the group when nonempty, else
    /// the session; `None` for an untagged request.
    pub(crate) fn of(cache_group_id: &str, session_id: &str) -> Option<Self> {
        if !cache_group_id.is_empty() {
            Some(Self::Group(cache_group_id.to_owned()))
        } else if !session_id.is_empty() {
            Some(Self::Session(session_id.to_owned()))
        } else {
            None
        }
    }
}

/// Why a request's `cache_demote_after_s` cannot be honored, if it cannot.
pub(crate) fn refusal(
    demote_after_s: f64,
    owner: Option<&CacheOwner>,
    deferred_demotion: bool,
) -> Option<String> {
    // NaN fails the range check too.
    if !(0.0..=MAX_CACHE_DEMOTE_AFTER_S).contains(&demote_after_s) {
        Some(format!(
            "cache_demote_after_s must be within [0, {MAX_CACHE_DEMOTE_AFTER_S}] seconds"
        ))
    } else if owner.is_none() {
        Some("cache_demote_after_s needs a cache_group_id or cache_session_id".to_owned())
    } else if !deferred_demotion {
        Some(
            "cache_demote_after_s needs an engine whose scheduler replica has one member"
                .to_owned(),
        )
    } else {
        None
    }
}

/// The owners whose demotion came due, by ID namespace, each sorted.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Due {
    pub cache_group_ids: Vec<String>,
    pub session_ids: Vec<String>,
}

#[derive(Debug)]
struct Registered {
    owner: CacheOwner,
    demote_after: Option<Duration>,
}

#[derive(Debug, Default)]
struct OwnerState {
    /// Its registered requests not released yet.
    running: usize,
    /// When its idle blocks are demoted; set only while `running` is 0.
    due_at: Option<Instant>,
}

/// The cache owners' running requests and pending demotions. A request is
/// registered with the data plane's admission of it and released with the
/// data plane's release of it, so every registered request is released.
#[derive(Debug, Default)]
pub(crate) struct DeferredDemotions {
    requests: HashMap<String, Registered>,
    owners: HashMap<CacheOwner, OwnerState>,
    /// Owners with a `due_at`: a round with none skips the scan.
    scheduled: usize,
}

impl DeferredDemotions {
    /// `rid`, a request of `owner`, was admitted: the owner is running again,
    /// which cancels its pending demotion.
    pub(crate) fn register(
        &mut self,
        rid: &str,
        owner: CacheOwner,
        demote_after: Option<Duration>,
    ) {
        let state = self.owners.entry(owner.clone()).or_default();
        state.running += 1;
        if state.due_at.take().is_some() {
            self.scheduled -= 1;
        }
        let previous = self.requests.insert(
            rid.to_owned(),
            Registered {
                owner,
                demote_after,
            },
        );
        assert!(previous.is_none(), "request {rid} registered twice");
    }

    /// `rids` ended at `now`. An owner left with no running request is
    /// demoted after the delay of its request that ended last. A request
    /// that was never registered (an untagged one) is skipped.
    pub(crate) fn release(&mut self, rids: &[String], now: Instant) {
        for rid in rids {
            let Some(Registered {
                owner,
                demote_after,
            }) = self.requests.remove(rid)
            else {
                continue;
            };
            let state = self
                .owners
                .get_mut(&owner)
                .expect("a registered request's owner is tracked");
            state.running -= 1;
            if state.running > 0 {
                continue;
            }
            match demote_after {
                Some(delay) => {
                    state.due_at = Some(now + delay);
                    self.scheduled += 1;
                }
                None => {
                    self.owners.remove(&owner);
                }
            }
        }
    }

    /// Take the owners whose demotion is due at `now`.
    pub(crate) fn take_due(&mut self, now: Instant) -> Due {
        let mut due = Due::default();
        if self.scheduled == 0 {
            return due;
        }
        self.owners.retain(|owner, state| {
            if state.due_at.is_none_or(|at| at > now) {
                return true;
            }
            match owner {
                CacheOwner::Group(id) => due.cache_group_ids.push(id.clone()),
                CacheOwner::Session(id) => due.session_ids.push(id.clone()),
            }
            false
        });
        self.scheduled -= due.cache_group_ids.len() + due.session_ids.len();
        due.cache_group_ids.sort_unstable();
        due.session_ids.sort_unstable();
        due
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(id: &str) -> CacheOwner {
        CacheOwner::Group(id.to_owned())
    }

    fn groups(ids: &[&str]) -> Due {
        Due {
            cache_group_ids: ids.iter().map(|id| (*id).to_owned()).collect(),
            session_ids: Vec::new(),
        }
    }

    fn rids(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|id| (*id).to_owned()).collect()
    }

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn the_group_owns_before_the_session() {
        assert_eq!(CacheOwner::of("g", "s"), Some(group("g")));
        assert_eq!(
            CacheOwner::of("", "s"),
            Some(CacheOwner::Session("s".to_owned()))
        );
        assert_eq!(CacheOwner::of("", ""), None);
    }

    #[test]
    fn an_idle_owner_is_demoted_after_the_delay() {
        let t0 = Instant::now();
        let mut demotions = DeferredDemotions::default();
        demotions.register("r", group("agent"), Some(2 * SECOND));
        assert_eq!(demotions.take_due(t0 + 10 * SECOND), Due::default());
        demotions.release(&rids(&["r"]), t0);
        assert_eq!(demotions.take_due(t0 + SECOND), Due::default());
        assert_eq!(demotions.take_due(t0 + 2 * SECOND), groups(&["agent"]));
        // Demoted once: nothing stays scheduled.
        assert_eq!(demotions.take_due(t0 + 60 * SECOND), Due::default());
    }

    #[test]
    fn a_zero_delay_is_due_at_once() {
        let t0 = Instant::now();
        let mut demotions = DeferredDemotions::default();
        demotions.register("r", group("agent"), Some(Duration::ZERO));
        demotions.release(&rids(&["r"]), t0);
        assert_eq!(demotions.take_due(t0), groups(&["agent"]));
    }

    #[test]
    fn a_returning_owner_cancels_its_demotion() {
        let t0 = Instant::now();
        let mut demotions = DeferredDemotions::default();
        demotions.register("turn-1", group("agent"), Some(2 * SECOND));
        demotions.release(&rids(&["turn-1"]), t0);
        // Back before the deadline, then off to a step that keeps its cache.
        demotions.register("turn-2", group("agent"), None);
        demotions.release(&rids(&["turn-2"]), t0 + SECOND);
        assert_eq!(demotions.take_due(t0 + 60 * SECOND), Due::default());
    }

    #[test]
    fn the_delay_of_the_request_that_ends_last_applies() {
        let t0 = Instant::now();
        let mut demotions = DeferredDemotions::default();
        demotions.register("short", group("agent"), Some(SECOND));
        demotions.register("long", group("agent"), Some(10 * SECOND));
        // The owner still runs "long": nothing is scheduled.
        demotions.release(&rids(&["short"]), t0);
        assert_eq!(demotions.take_due(t0 + 5 * SECOND), Due::default());
        demotions.release(&rids(&["long"]), t0 + 5 * SECOND);
        assert_eq!(demotions.take_due(t0 + 14 * SECOND), Due::default());
        assert_eq!(demotions.take_due(t0 + 15 * SECOND), groups(&["agent"]));
    }

    #[test]
    fn owners_are_timed_independently_and_by_namespace() {
        let t0 = Instant::now();
        let mut demotions = DeferredDemotions::default();
        demotions.register("a", group("b-agent"), Some(SECOND));
        demotions.register("b", group("a-agent"), Some(SECOND));
        demotions.register("c", CacheOwner::Session("chat".to_owned()), Some(SECOND));
        demotions.register("d", group("late"), Some(5 * SECOND));
        demotions.release(&rids(&["a", "b", "c", "d"]), t0);
        assert_eq!(
            demotions.take_due(t0 + SECOND),
            Due {
                cache_group_ids: rids(&["a-agent", "b-agent"]),
                session_ids: rids(&["chat"]),
            }
        );
        assert_eq!(demotions.take_due(t0 + 5 * SECOND), groups(&["late"]));
    }

    #[test]
    fn unregistered_requests_are_skipped() {
        let t0 = Instant::now();
        let mut demotions = DeferredDemotions::default();
        demotions.release(&rids(&["untagged"]), t0);
        assert_eq!(demotions.take_due(t0), Due::default());
    }

    #[test]
    #[should_panic(expected = "registered twice")]
    fn a_request_is_registered_once() {
        let mut demotions = DeferredDemotions::default();
        demotions.register("r", group("agent"), None);
        demotions.register("r", group("agent"), None);
    }

    #[test]
    fn refusals_name_the_reason() {
        let owner = group("agent");
        assert_eq!(refusal(0.0, Some(&owner), true), None);
        assert_eq!(refusal(MAX_CACHE_DEMOTE_AFTER_S, Some(&owner), true), None);
        for bad in [
            -1.0,
            f64::NAN,
            f64::INFINITY,
            MAX_CACHE_DEMOTE_AFTER_S + 1.0,
        ] {
            let message = refusal(bad, Some(&owner), true).unwrap();
            assert!(message.contains("within"), "{message}");
        }
        assert!(refusal(1.0, None, true).unwrap().contains("cache_group_id"));
        assert!(refusal(1.0, Some(&owner), false)
            .unwrap()
            .contains("one member"));
    }
}
