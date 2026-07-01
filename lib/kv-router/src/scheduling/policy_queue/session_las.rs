// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

// llm-d program-aware LAS defaults.
const SERVICE_WEIGHT: f64 = 0.8;
const HEAD_WAIT_WEIGHT: f64 = 0.2;
const SESSION_TTL_SECS: f64 = 60.0 * 60.0;
const SWEEP_INTERVAL_SECS: f64 = 5.0 * 60.0;

pub(super) struct SessionLas {
    sessions: HashMap<String, SessionState>,
    last_sweep: f64,
}

#[derive(Default)]
struct SessionState {
    attained_service: usize,
    pending: bool,
    last_active: f64,
}

#[derive(Default)]
pub(super) struct ScoreBounds {
    service: Option<(f64, f64)>,
    wait: Option<(f64, f64)>,
}

impl SessionLas {
    pub(super) fn new() -> Self {
        Self {
            sessions: HashMap::new(),
            last_sweep: 0.0,
        }
    }

    pub(super) fn reserve(&mut self, session_id: &str, now: f64) -> bool {
        self.sweep(now);
        let state = self.sessions.entry(session_id.to_string()).or_default();
        if state.pending {
            return false;
        }
        state.pending = true;
        state.last_active = now;
        true
    }

    pub(super) fn dispatch(&mut self, session_id: &str, service: usize, now: f64) {
        self.sweep(now);
        let state = self.sessions.entry(session_id.to_string()).or_default();
        state.pending = false;
        state.attained_service = state.attained_service.saturating_add(service);
        state.last_active = now;
    }

    pub(super) fn attained_service(&self, session_id: &str) -> f64 {
        self.sessions
            .get(session_id)
            .map_or(0.0, |state| state.attained_service as f64)
    }

    pub(super) fn rebuild_pending<'a>(&mut self, session_ids: impl Iterator<Item = &'a str>) {
        for state in self.sessions.values_mut() {
            state.pending = false;
        }
        for session_id in session_ids {
            self.sessions
                .entry(session_id.to_string())
                .or_default()
                .pending = true;
        }
    }

    fn sweep(&mut self, now: f64) {
        if now - self.last_sweep < SWEEP_INTERVAL_SECS {
            return;
        }
        self.sessions
            .retain(|_, state| state.pending || now - state.last_active < SESSION_TTL_SECS);
        self.last_sweep = now;
    }
}

impl ScoreBounds {
    pub(super) fn observe(&mut self, service: f64, wait: f64) {
        observe(&mut self.service, service);
        observe(&mut self.wait, wait);
    }

    pub(super) fn score(&self, service: f64, wait: f64) -> f64 {
        SERVICE_WEIGHT * (1.0 - normalize(service, self.service))
            + HEAD_WAIT_WEIGHT * normalize(wait, self.wait)
    }
}

fn observe(bounds: &mut Option<(f64, f64)>, value: f64) {
    match bounds {
        Some((min, max)) => {
            *min = min.min(value);
            *max = max.max(value);
        }
        None => *bounds = Some((value, value)),
    }
}

fn normalize(value: f64, bounds: Option<(f64, f64)>) -> f64 {
    let Some((min, max)) = bounds else {
        return 0.5;
    };
    if min == max {
        0.5
    } else {
        (value - min) / (max - min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_sessions_expire_but_pending_sessions_do_not() {
        let mut las = SessionLas::new();
        las.dispatch("idle", 100, 0.0);
        assert!(las.reserve("pending", 0.0));

        las.dispatch("trigger", 1, SESSION_TTL_SECS + 1.0);

        assert_eq!(las.attained_service("idle"), 0.0);
        assert!(!las.reserve("pending", SESSION_TTL_SECS + 1.0));
    }
}
