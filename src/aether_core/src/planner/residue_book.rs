use super::*;

/// Min ns between re-proofs of a weakened residue label; bounds cost and DONE flapping.
pub(super) const RESIDUE_RECHECK_NS: Timestamp = 2_000_000_000;

/// Min ns before re-searching a cluster whose search spent its ray budget.
pub(super) const RESIDUE_RETRY_NS: Timestamp = 10_000_000_000;

/// Residue work per planning cycle, in `residue::Meter` units (about 1 ns each).
pub(super) const RESIDUE_SLICE_UNITS: u64 = 20_000_000;

#[derive(Debug, Clone, PartialEq)]
pub(super) enum LiveVerdict {
    Observable(Witness),
    Doubt { why: DoubtReason, at: Timestamp },
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ResidueRecord {
    pub(super) cells: Vec<GVox>,
    pub(super) proof: ResidueProof,
    pub(super) proved_at: Timestamp,
    pub(super) pending: bool,
    scan: Option<WeakScan>,
    queued: Option<DirtyBox>,
}

impl ResidueRecord {
    fn new(cells: Vec<GVox>, proof: ResidueProof, proved_at: Timestamp) -> Self {
        ResidueRecord {
            cells,
            proof,
            proved_at,
            pending: false,
            scan: None,
            queued: None,
        }
    }

    pub(super) fn unscanned(&self) -> bool {
        self.scan.is_some() || self.queued.is_some()
    }

    fn queue_dirt(&mut self, d: DirtyBox) {
        let b = &self.proof.bounds;
        let lo = [0, 1, 2].map(|k| b.lo[k].max(d.0[k]));
        let hi = [0, 1, 2].map(|k| b.hi[k].min(d.1[k]));
        if (0..3).all(|k| lo[k] <= hi[k]) {
            self.queued = Some(dirty_union(self.queued, (lo, hi)));
        }
    }

    /// Returns false if the meter ran out before the scans finished.
    fn scan_step(&mut self, grid: &VoxelGrid, policy: &ResiduePolicy, meter: &mut Meter) -> bool {
        while !self.pending {
            if self.scan.is_none() {
                match self.queued.take() {
                    Some(d) => self.scan = WeakScan::new(&self.proof, d),
                    None => return true,
                }
                continue;
            }
            let scan = self.scan.as_mut().expect("a scan");
            match scan.step(&self.proof, grid, policy, meter) {
                Some(true) => {
                    self.pending = true;
                    self.scan = None;
                    self.queued = None;
                }
                Some(false) => self.scan = None,
                None => return false,
            }
        }
        true
    }
}

#[derive(Debug, Clone)]
pub(super) struct ResidueJob {
    cells: Vec<GVox>,
    pub(super) job: ProofJob,
    pub(super) started_at: Timestamp,
    dirty_since: Option<DirtyBox>,
    outcome: Option<(ResidueVerdict, u64)>,
    pub(super) done_wait: bool,
}

impl ResidueJob {
    pub(super) fn new(cells: Vec<GVox>, job: ProofJob, started_at: Timestamp) -> Self {
        ResidueJob {
            cells,
            job,
            started_at,
            dirty_since: None,
            outcome: None,
            done_wait: false,
        }
    }

    pub(super) fn running(&self) -> bool {
        self.outcome.is_none()
    }
}

/// One DONE-entry episode; it waits only for the jobs fixed at its first call.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct DoneEntry {
    since: Timestamp,
    last: Timestamp,
    deferred: u32,
    pub(super) forced: Vec<u64>,
    logged: Option<(Vec<u64>, Vec<u64>)>,
}

fn dirty_union(a: Option<DirtyBox>, (lo, hi): DirtyBox) -> DirtyBox {
    match a {
        None => (lo, hi),
        Some((a, b)) => (
            [0, 1, 2].map(|k| a[k].min(lo[k])),
            [0, 1, 2].map(|k| b[k].max(hi[k])),
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Work {
    DoneEntry,
    Scans,
    Reproofs,
    Firsts,
}

fn step_jobs<'a>(
    grid: &VoxelGrid,
    jobs: impl Iterator<Item = &'a mut ResidueJob>,
    meter: &mut Meter,
    done: bool,
) {
    for job in jobs {
        if job.running() && (job.done_wait || !done) {
            job.outcome = job.job.step(grid, meter);
        }
    }
}

fn residue_work(
    grid: &VoxelGrid,
    book: &mut ResidueBook,
    policy: &ResiduePolicy,
    kind: Work,
    meter: &mut Meter,
) {
    match kind {
        Work::DoneEntry => {
            step_jobs(grid, book.reproofs.values_mut(), meter, true);
            step_jobs(grid, book.firsts.iter_mut().map(|(_, j)| j), meter, true);
        }
        Work::Scans => {
            for rec in book.records.values_mut() {
                if !rec.scan_step(grid, policy, meter) {
                    return;
                }
            }
        }
        Work::Reproofs => step_jobs(grid, book.reproofs.values_mut(), meter, false),
        Work::Firsts => step_jobs(grid, book.firsts.iter_mut().map(|(_, j)| j), meter, false),
    }
}

fn residue_busy(book: &ResidueBook, kind: Work) -> bool {
    match kind {
        Work::DoneEntry => book
            .reproofs
            .values()
            .chain(book.firsts.iter().map(|(_, j)| j))
            .any(|j| j.done_wait && j.running()),
        Work::Scans => book.records.values().any(|r| !r.pending && r.unscanned()),
        Work::Reproofs => book.reproofs.values().any(ResidueJob::running),
        Work::Firsts => book.firsts.iter().any(|(_, j)| j.running()),
    }
}

#[derive(Debug, Default)]
pub(super) struct ResidueBook {
    pub(super) verdicts: HashMap<u64, LiveVerdict>,
    /// Ordered for deterministic iteration.
    pub(super) records: BTreeMap<u64, ResidueRecord>,
    dirty: Option<DirtyBox>,
    pub(super) deferred: Vec<u64>,
    pub(super) firsts: VecDeque<(u64, ResidueJob)>,
    pub(super) reproofs: BTreeMap<u64, ResidueJob>,
    pub(super) meter: Option<(Timestamp, Meter)>,
    pub(super) done_entry: Option<DoneEntry>,
    /// Diagnostics only; no decision reads it.
    pub(super) trail: UnobsTrail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TrailVerdict {
    Observable {
        pose: GVox,
        f: GVox,
        u: GVox,
        front: bool,
    },
    Doubt(DoubtReason),
    Deferred,
    Residue,
}

impl TrailVerdict {
    pub(super) fn of(v: &LiveVerdict, needs_front: &dyn Fn(&Witness) -> bool) -> Self {
        match v {
            LiveVerdict::Observable(w) => TrailVerdict::Observable {
                pose: w.pose,
                f: w.target.f,
                u: w.target.u,
                front: needs_front(w),
            },
            LiveVerdict::Doubt { why, .. } => TrailVerdict::Doubt(*why),
        }
    }

    pub(super) fn released(v: &LiveVerdict) -> Self {
        Self::of(v, &|_| false)
    }

    fn live(
        book_verdicts: &HashMap<u64, LiveVerdict>,
        deferred: &HashSet<u64>,
        id: u64,
        needs_front: &dyn Fn(&Witness) -> bool,
    ) -> Option<Self> {
        if deferred.contains(&id) {
            return Some(TrailVerdict::Deferred);
        }
        book_verdicts
            .get(&id)
            .map(|v| TrailVerdict::of(v, needs_front))
    }
}

/// Verdict log: one line per live cluster each time its verdict changes.
#[derive(Debug, Default)]
pub(super) struct UnobsTrail {
    logged: HashMap<u64, TrailVerdict>,
    #[cfg(test)]
    last_line: HashMap<u64, String>,
}

impl UnobsTrail {
    fn note(&mut self, id: u64, v: TrailVerdict, _line: &str) {
        self.logged.insert(id, v);
        #[cfg(test)]
        self.last_line.insert(id, _line.to_string());
    }

    pub(super) fn last(&self, id: u64) -> Option<TrailVerdict> {
        self.logged.get(&id).copied()
    }

    fn change(&mut self, id: u64, v: TrailVerdict, res: f32) -> Option<String> {
        if self.logged.get(&id) == Some(&v) {
            return None;
        }
        let line = format_unobs_trail_line(id, v, res);
        self.note(id, v, &line);
        Some(line)
    }

    fn observe(
        &mut self,
        verdicts: &HashMap<u64, LiveVerdict>,
        deferred: &[u64],
        live: &[FrontierCluster],
        residue: &[FrontierCluster],
        res: f32,
        needs_front: &dyn Fn(&Witness) -> bool,
    ) -> Vec<String> {
        let deferred: HashSet<u64> = deferred.iter().copied().collect();
        let mut lines = Vec::new();
        for c in live {
            let Some(v) = TrailVerdict::live(verdicts, &deferred, c.id, needs_front) else {
                continue;
            };
            lines.extend(self.change(c.id, v, res));
        }
        let keep: HashSet<u64> = live.iter().chain(residue).map(|c| c.id).collect();
        self.logged.retain(|id, _| keep.contains(id));
        #[cfg(test)]
        self.last_line.retain(|id, _| keep.contains(id));
        lines
    }

    #[cfg(test)]
    fn check_current(
        &self,
        verdicts: &HashMap<u64, LiveVerdict>,
        deferred: &[u64],
        live: &[FrontierCluster],
        residue: &[FrontierCluster],
        res: f32,
        needs_front: &dyn Fn(&Witness) -> bool,
    ) {
        for c in residue {
            if let Some(line) = self.last_line.get(&c.id) {
                assert_eq!(
                    parse_unobs_verdict_line(line, res),
                    Some((c.id, TrailVerdict::Residue)),
                    "UNOBS-LOG: residue cluster {}'s last line: {line}",
                    c.id
                );
            }
        }
        let deferred: HashSet<u64> = deferred.iter().copied().collect();
        for c in live {
            let held = TrailVerdict::live(verdicts, &deferred, c.id, needs_front);
            assert!(
                held.is_some(),
                "UNOBS-LOG: live cluster {} unjudged and not deferred",
                c.id
            );
            let line = self.last_line.get(&c.id).unwrap_or_else(|| {
                panic!(
                    "UNOBS-LOG: live cluster {} ({held:?}) has no UNOBS line",
                    c.id
                )
            });
            assert_eq!(
                parse_unobs_verdict_line(line, res),
                Some((c.id, held.expect("judged"))),
                "UNOBS-LOG: the last line on cluster {} is not its verdict: {line}",
                c.id
            );
        }
    }
}

/// The voxel in front of the face between `f` and `u`, on f's side.
pub(super) fn front_voxel(f: GVox, u: GVox) -> GVox {
    [0, 1, 2].map(|k| 2 * f[k] - u[k])
}

#[cfg(test)]
pub(super) fn parse_unobs_verdict_line(line: &str, res: f32) -> Option<(u64, TrailVerdict)> {
    let id_after = |prefix: &str| -> Option<(u64, &str)> {
        let rest = line.strip_prefix(prefix)?;
        let (id, tail) = rest.split_once(' ')?;
        Some((id.parse().ok()?, tail))
    };
    let witness = |s: &str| -> Option<TrailVerdict> {
        let s = s.strip_prefix("a pose at (")?;
        let (p, s) = s.split_once(") images its UNKNOWN face (")?;
        let (f, s) = s.split_once(")->(")?;
        let (u, rest) = s.split_once(')')?;
        let nums = |t: &str| -> Option<Vec<f32>> {
            t.split(", ").map(|x| x.parse::<f32>().ok()).collect()
        };
        let cell = |t: &str| -> Option<GVox> {
            let v: Vec<i32> = t
                .split(", ")
                .map(|x| x.parse().ok())
                .collect::<Option<_>>()?;
            v.try_into().ok()
        };
        let p = nums(p)?;
        let pose: GVox = [0, 1, 2].map(|k| (p[k] / res).floor() as i32);
        let (f, u) = (cell(f)?, cell(u)?);
        let front = match rest.strip_prefix(" through its OCCUPIED front voxel (") {
            Some(t) => {
                let (w, _) = t.split_once(')')?;
                if cell(w)? != front_voxel(f, u) {
                    return None;
                }
                true
            }
            None => false,
        };
        Some(TrailVerdict::Observable { pose, f, u, front })
    };
    let reason = |s: &str| -> Option<DoubtReason> {
        [
            DoubtReason::NoBand,
            DoubtReason::MemberOutOfWindow,
            DoubtReason::HorizonTarget,
            DoubtReason::NoTarget,
            DoubtReason::Unreadable,
            DoubtReason::Budget,
            DoubtReason::MemberChanged,
        ]
        .into_iter()
        .find(|r| r.as_str() == s)
    };
    if let Some((id, tail)) = id_after("[AETHER] UNOBS: cluster ") {
        if tail.starts_with("is unobservable residue") {
            return Some((id, TrailVerdict::Residue));
        }
        if let Some(t) = tail.strip_prefix("observable — ") {
            return Some((id, witness(t)?));
        }
        if let Some(t) = tail.strip_prefix("in doubt — ") {
            let (why, _) = t.split_once(" — stays a cluster")?;
            return Some((id, TrailVerdict::Doubt(reason(why)?)));
        }
        if tail.starts_with("deferred — ") {
            return Some((id, TrailVerdict::Deferred));
        }
        return None;
    }
    if let Some((id, tail)) = id_after("[AETHER] UNOBS: residue cluster ") {
        let t = tail.strip_prefix("released — its search box changed: ")?;
        if let Some(t) = t.strip_prefix("no longer provable (") {
            let (why, _) = t.split_once(") — back in the live set")?;
            return Some((id, TrailVerdict::Doubt(reason(why)?)));
        }
        return Some((id, witness(t)?));
    }
    None
}

impl ResidueBook {
    pub(super) fn note_dirty(&mut self, dirty: Option<DirtyBox>) {
        let Some(d) = dirty else {
            return;
        };
        self.dirty = Some(dirty_union(self.dirty, d));
        for job in self
            .reproofs
            .values_mut()
            .chain(self.firsts.iter_mut().map(|(_, j)| j))
        {
            job.dirty_since = Some(dirty_union(job.dirty_since, d));
        }
    }

    pub(super) fn is_unjudged(&self, id: u64) -> bool {
        !self.verdicts.contains_key(&id) && self.firsts.iter().any(|(j, _)| *j == id)
    }

    pub(super) fn unjudged(&self) -> Vec<u64> {
        self.firsts
            .iter()
            .map(|(id, _)| *id)
            .filter(|id| !self.verdicts.contains_key(id))
            .collect()
    }

    pub(super) fn unjudged_unretired(
        &self,
        frontiers: &FrontierSet,
        max_visits: u8,
        skip_retired: &HashSet<u64>,
    ) -> usize {
        frontiers
            .clusters()
            .iter()
            .filter(|c| c.visits < max_visits && !skip_retired.contains(&c.id))
            .filter(|c| self.is_unjudged(c.id))
            .count()
    }

    pub(super) fn idle(&self) -> bool {
        self.reproofs.is_empty()
            && self.firsts.is_empty()
            && self.records.values().all(|r| !r.unscanned())
    }

    pub(super) fn done_waiting(&self) -> (Vec<u64>, Vec<u64>) {
        (
            self.reproofs
                .iter()
                .filter(|(_, j)| j.done_wait && j.running())
                .map(|(id, _)| *id)
                .collect(),
            self.firsts
                .iter()
                .filter(|(_, j)| j.done_wait && j.running())
                .map(|(id, _)| *id)
                .collect(),
        )
    }
}

pub(super) const SKIN_V_LABEL_TEXT: &str =
    "; U3-V: after an unseen dwell at its region a pose counts only if it also passes the VIS bar";

impl PlannerState {
    pub(super) fn residue_policy(&self) -> ResiduePolicy {
        // Recentering keeps the drone RECENTER_MARGIN_XY of the extent inside each x/y edge.
        let (dx, dy, _) = self.grid.dims();
        let extent = dx.min(dy) as f32 * self.grid.resolution();
        ResiduePolicy {
            corridor: self.config.routing_policy(),
            flight_band: self.config.flight_band,
            gain_band: self.config.gain_band,
            ray_budget: RESIDUE_RAY_BUDGET,
            range_m: RESIDUE_RANGE_M,
            window_reach_m: extent * (1.0 - RECENTER_MARGIN_XY),
            vis_bar: false,
        }
    }

    /// Whether cluster `id` lies in a region where a viewing dwell ended unseen.
    pub(super) fn skin_marked(&self, id: u64) -> bool {
        self.frontiers
            .clusters()
            .iter()
            .chain(self.frontiers.residue())
            .find(|c| c.id == id)
            .is_some_and(|c| self.frontiers.region_unseen(c.approach))
    }

    pub(super) fn cluster_policy(&self, policy: &ResiduePolicy, id: u64) -> ResiduePolicy {
        ResiduePolicy {
            vis_bar: policy.vis_bar || self.skin_marked(id),
            ..*policy
        }
    }

    pub(super) fn residue_seeds(&self, drone_pos: [f32; 3]) -> Vec<[f32; 3]> {
        let mut seeds: Vec<[f32; 3]> = self
            .graph
            .node_ids()
            .filter_map(|n| self.graph.position(n))
            .map(|p| [p.x, p.y, p.z])
            .collect();
        seeds.push(drone_pos);
        seeds
    }

    fn residue_slice_units(&self) -> u64 {
        #[cfg(test)]
        if let Some(u) = self.unobs_slice_units {
            return u;
        }
        RESIDUE_SLICE_UNITS
    }

    fn residue_meter(&self, now: Timestamp) -> Meter {
        match self.residue.meter {
            Some((at, m)) if at == now => m,
            _ => Meter::new(self.residue_slice_units()),
        }
    }

    fn unobs_line(&mut self, line: String) {
        eprintln!("{line}");
        #[cfg(test)]
        {
            self.unobs_log_lines.push(line.clone());
            self.unobs_lines.push(line);
        }
    }

    /// Re-judges residue labels and live clusters; runs before every ranking and DONE cycle.
    pub(super) fn refresh_residue(&mut self, drone_pos: [f32; 3]) {
        let policy = self.residue_policy();
        if policy.flight_band.is_none() {
            self.residue.dirty = None;
            return;
        }
        let now = self.last_now;
        let mut meter = self.residue_meter(now);
        let gone: Vec<u64> = self
            .residue
            .records
            .keys()
            .copied()
            .filter(|id| !self.frontiers.is_residue(*id))
            .collect();
        let mut dissolved: Vec<(u64, ResidueRecord)> = Vec::new();
        for id in gone {
            let rec = self.residue.records.remove(&id).expect("listed");
            self.residue.reproofs.remove(&id);
            self.unobs_line(format_residue_dissolved_line(id, rec.cells.len()));
            dissolved.push((id, rec));
        }
        if let Some(region) = self.residue.dirty.take() {
            for rec in self.residue.records.values_mut() {
                if !rec.pending {
                    rec.queue_dirt(region);
                }
            }
        }
        // A label proved under the vis bar whose region was since unmarked must be re-proved.
        let unmarked: Vec<u64> = self
            .residue
            .records
            .iter()
            .filter(|(id, r)| r.proof.bar.is_some() && !r.pending && !self.skin_marked(**id))
            .map(|(id, _)| *id)
            .collect();
        for id in unmarked {
            let rec = self.residue.records.get_mut(&id).expect("listed");
            rec.pending = true;
            rec.scan = None;
            rec.queued = None;
        }
        let share = if self.residue.done_entry.is_some() {
            0
        } else {
            meter.left() / 2
        };
        let mut sub = Meter::new(share);
        residue_work(
            &self.grid,
            &mut self.residue,
            &policy,
            Work::Scans,
            &mut sub,
        );
        meter.spend(sub.spent());
        let mut seeds: Option<Vec<[f32; 3]>> = None;
        self.start_reproofs(false, &policy, drone_pos, &mut seeds);
        let live: Vec<(u64, Vec<GVox>)> = self
            .frontiers
            .clusters()
            .iter()
            .map(|c| (c.id, c.cells.clone()))
            .collect();
        let alive: HashSet<u64> = live.iter().map(|(id, _)| *id).collect();
        self.residue.verdicts.retain(|id, _| alive.contains(id));
        self.residue.firsts.retain(|(id, _)| alive.contains(id));
        for (id, cells) in live {
            let cpolicy = self.cluster_policy(&policy, id);
            match self.residue.verdicts.get(&id) {
                Some(LiveVerdict::Observable(w))
                    if witness_counts(&self.grid, w, &cpolicy, &cells) =>
                {
                    continue;
                }
                Some(LiveVerdict::Doubt {
                    why: DoubtReason::Budget,
                    at,
                }) if now.saturating_sub(*at) < RESIDUE_RETRY_NS => continue,
                _ => {}
            }
            // Only a proof without the vis bar is inherited; a successor's own sample may pass it.
            let mut scanned = 0_u64;
            let inherited = residue_targets(&cells, &self.grid, policy.gain_band)
                .ok()
                .and_then(|tg| {
                    dissolved.iter().find_map(|(from, rec)| {
                        (rec.proof.bar.is_none()
                            && subset_of(&rec.proof, &cells, &rec.cells, &tg)
                            && {
                                let (w, n) =
                                    weakened_counted(&rec.proof, &self.grid, &policy, None);
                                scanned += n;
                                !w
                            })
                        .then(|| {
                            (
                                *from,
                                ResidueProof {
                                    targets: tg.clone(),
                                    ..rec.proof.clone()
                                },
                            )
                        })
                    })
                });
            meter.spend(weakened_units(scanned));
            if let Some((from, proof)) = inherited {
                self.residue.firsts.retain(|(j, _)| *j != id);
                self.label_residue(id, cells, proof, Some(from), now);
                continue;
            }
            if let Some(k) = self.residue.firsts.iter().position(|(j, _)| *j == id) {
                if self.residue.firsts[k].1.job.barred() == cpolicy.vis_bar {
                    continue;
                }
                let (_, old) = self.residue.firsts.remove(k).expect("in range");
                let seeds = seeds.get_or_insert_with(|| self.residue_seeds(drone_pos));
                let job = ProofJob::first(&cells, &self.grid, &cpolicy, seeds);
                let mut again = ResidueJob::new(cells, job, now);
                again.done_wait = old.done_wait;
                self.residue.firsts.insert(k, (id, again));
                continue;
            }
            // A budget doubt is kept so the cluster stays rankable while its retry runs.
            if !matches!(
                self.residue.verdicts.get(&id),
                Some(LiveVerdict::Doubt {
                    why: DoubtReason::Budget,
                    ..
                })
            ) {
                self.residue.verdicts.remove(&id);
            }
            let seeds = seeds.get_or_insert_with(|| self.residue_seeds(drone_pos));
            let job = ProofJob::first(&cells, &self.grid, &cpolicy, seeds);
            self.residue
                .firsts
                .push_back((id, ResidueJob::new(cells, job, now)));
        }
        self.step_residue_jobs(&policy, &mut meter, drone_pos);
        self.residue.meter = Some((now, meter));
        self.residue.deferred = self.residue.unjudged();
        self.log_unobs_trail(&policy);
    }

    fn start_reproofs(
        &mut self,
        force: bool,
        policy: &ResiduePolicy,
        drone_pos: [f32; 3],
        seeds: &mut Option<Vec<[f32; 3]>>,
    ) -> Vec<u64> {
        let now = self.last_now;
        let rpolicy = self.reprove_policy(policy);
        let due: Vec<u64> = self
            .residue
            .records
            .iter()
            .filter(|(id, r)| {
                !self.residue.reproofs.contains_key(id)
                    && if force {
                        r.pending || r.unscanned()
                    } else {
                        r.pending && now.saturating_sub(r.proved_at) >= RESIDUE_RECHECK_NS
                    }
            })
            .map(|(id, _)| *id)
            .collect();
        for &id in &due {
            let rec = self.residue.records.get_mut(&id).expect("listed");
            rec.pending = true;
            rec.scan = None;
            rec.queued = None;
            let cells = rec.cells.clone();
            let seeds = seeds.get_or_insert_with(|| self.residue_seeds(drone_pos));
            let lpolicy = self.cluster_policy(&rpolicy, id);
            let job = self.reprove_job(&cells, &lpolicy, seeds);
            self.residue
                .reproofs
                .insert(id, ResidueJob::new(cells, job, now));
        }
        due
    }

    /// DONE-entry jobs first; then scans, re-proofs and first proofs share the rest fairly.
    fn step_residue_jobs(
        &mut self,
        policy: &ResiduePolicy,
        meter: &mut Meter,
        drone_pos: [f32; 3],
    ) -> bool {
        residue_work(
            &self.grid,
            &mut self.residue,
            policy,
            Work::DoneEntry,
            meter,
        );
        let kinds = [Work::Scans, Work::Reproofs, Work::Firsts];
        let busy: Vec<Work> = kinds
            .into_iter()
            .filter(|&k| residue_busy(&self.residue, k))
            .collect();
        let mut left = busy.len() as u64;
        for k in busy {
            let mut sub = Meter::new(meter.left() / left.max(1));
            residue_work(&self.grid, &mut self.residue, policy, k, &mut sub);
            meter.spend(sub.spent());
            left -= 1;
        }
        for k in kinds {
            residue_work(&self.grid, &mut self.residue, policy, k, meter);
        }
        let released = self.apply_reproofs();
        self.apply_firsts(policy, drone_pos);
        residue_work(&self.grid, &mut self.residue, policy, Work::Scans, meter);
        released
    }

    fn apply_reproofs(&mut self) -> bool {
        let now = self.last_now;
        let res = self.grid.resolution();
        let ended: Vec<u64> = self
            .residue
            .reproofs
            .iter()
            .filter(|(_, j)| !j.running())
            .map(|(id, _)| *id)
            .collect();
        let mut released = false;
        for id in ended {
            let job = self.residue.reproofs.remove(&id).expect("listed");
            if !self.frontiers.is_residue(id) || !self.residue.records.contains_key(&id) {
                continue;
            }
            let (verdict, _) = job.outcome.expect("ended");
            match verdict {
                ResidueVerdict::Residue(proof) => {
                    let rec = self.residue.records.get_mut(&id).expect("held");
                    let rule_changed = rec.proof.bar.is_some() != proof.bar.is_some();
                    let hold = rule_changed.then(|| format_residue_hold_line(id, &proof));
                    rec.proof = proof;
                    rec.proved_at = job.started_at;
                    rec.pending = false;
                    rec.scan = None;
                    rec.queued = None;
                    if let Some(d) = job.dirty_since {
                        rec.queue_dirt(d);
                    }
                    if let Some(line) = hold {
                        self.unobs_line(line);
                    }
                }
                ResidueVerdict::Observable(w) => {
                    self.release_residue(id, LiveVerdict::Observable(w), res);
                    released = true;
                }
                ResidueVerdict::Doubt(why) => {
                    self.release_residue(id, LiveVerdict::Doubt { why, at: now }, res);
                    released = true;
                }
            }
        }
        released
    }

    fn apply_firsts(&mut self, policy: &ResiduePolicy, drone_pos: [f32; 3]) {
        let now = self.last_now;
        let mut k = 0;
        while k < self.residue.firsts.len() {
            if self.residue.firsts[k].1.running() {
                k += 1;
                continue;
            }
            let (id, job) = self.residue.firsts.remove(k).expect("in range");
            if !self.frontiers.is_alive(id) {
                continue;
            }
            let (verdict, _) = job.outcome.expect("ended");
            match verdict {
                ResidueVerdict::Residue(proof) => {
                    let covered = held_targets(
                        &job.cells,
                        &self.grid,
                        policy.gain_band,
                        policy.corridor.reach,
                    )
                    .is_ok_and(|tg| subset_of(&proof, &job.cells, &job.cells, &tg));
                    if !covered {
                        let seeds = self.residue_seeds(drone_pos);
                        let cpolicy = self.cluster_policy(policy, id);
                        let fresh = ProofJob::first(&job.cells, &self.grid, &cpolicy, &seeds);
                        let mut again = ResidueJob::new(job.cells, fresh, now);
                        again.done_wait = job.done_wait;
                        self.residue.firsts.insert(k, (id, again));
                        k += 1;
                        continue;
                    }
                    self.label_residue(id, job.cells, proof, None, job.started_at);
                    if let (Some(rec), Some(d)) =
                        (self.residue.records.get_mut(&id), job.dirty_since)
                    {
                        rec.queue_dirt(d);
                    }
                }
                ResidueVerdict::Observable(w) => {
                    self.residue.verdicts.insert(id, LiveVerdict::Observable(w));
                }
                ResidueVerdict::Doubt(why) => {
                    self.residue
                        .verdicts
                        .insert(id, LiveVerdict::Doubt { why, at: now });
                }
            }
        }
    }

    pub(super) fn advance_residue(&mut self, drone_pos: [f32; 3]) {
        let now = self.last_now;
        if self
            .residue
            .done_entry
            .as_ref()
            .is_some_and(|e| e.last != now)
        {
            self.end_done_entry(false);
        }
        if self.residue.idle() {
            return;
        }
        let policy = self.residue_policy();
        if policy.flight_band.is_none() {
            return;
        }
        let mut meter = self.residue_meter(now);
        let frontiers = &self.frontiers;
        self.residue
            .reproofs
            .retain(|id, _| frontiers.is_residue(*id));
        self.residue
            .firsts
            .retain(|(id, _)| frontiers.is_alive(*id));
        for (id, rec) in self.residue.records.iter_mut() {
            if !frontiers.is_residue(*id) {
                rec.scan = None;
                rec.queued = None;
            }
        }
        self.step_residue_jobs(&policy, &mut meter, drone_pos);
        self.residue.meter = Some((now, meter));
        self.residue.deferred = self.residue.unjudged();
    }

    fn log_unobs_trail(&mut self, policy: &ResiduePolicy) {
        let res = self.grid.resolution();
        let grid = &self.grid;
        let needs_front = |w: &Witness| witness_needs_front(grid, w, policy);
        let book = &mut self.residue;
        let lines = book.trail.observe(
            &book.verdicts,
            &book.deferred,
            self.frontiers.clusters(),
            self.frontiers.residue(),
            res,
            &needs_front,
        );
        for line in lines {
            self.unobs_trail_line(line);
        }
        #[cfg(test)]
        {
            let grid = &self.grid;
            let needs_front = |w: &Witness| witness_needs_front(grid, w, policy);
            self.residue.trail.check_current(
                &self.residue.verdicts,
                &self.residue.deferred,
                self.frontiers.clusters(),
                self.frontiers.residue(),
                res,
                &needs_front,
            );
        }
    }

    pub(super) fn log_done_retired_trail(&mut self) {
        let retired: Vec<(u64, Option<TrailVerdict>)> = retired_ids(
            &self.frontiers,
            self.config.max_cluster_visits,
            &self.skip_retired,
        )
        .into_iter()
        .map(|id| (id, self.residue.trail.last(id)))
        .collect();
        if retired.is_empty() {
            return;
        }
        let line = format_unobs_done_retired_line(&retired, self.grid.resolution());
        self.unobs_trail_line(line);
    }

    fn unobs_trail_line(&mut self, line: String) {
        eprintln!("{line}");
        #[cfg(test)]
        self.unobs_log_lines.push(line);
    }

    fn reprove_policy(&self, policy: &ResiduePolicy) -> ResiduePolicy {
        #[cfg(test)]
        if let Some(b) = self.unobs_reprove_budget {
            return ResiduePolicy {
                ray_budget: b,
                ..*policy
            };
        }
        *policy
    }

    fn reprove_job(&self, cells: &[GVox], policy: &ResiduePolicy, seeds: &[[f32; 3]]) -> ProofJob {
        ProofJob::reprove(cells, &self.grid, policy, seeds)
    }

    /// Re-proves pending labels before DONE; returns true while DONE must wait.
    pub(super) fn reprove_pending_now(&mut self, drone_pos: [f32; 3]) -> bool {
        let policy = self.residue_policy();
        if policy.flight_band.is_none() {
            return false;
        }
        let now = self.last_now;
        let mut meter = self.residue_meter(now);
        if self.residue.done_entry.is_none() {
            let mut seeds = None;
            let forced = self.start_reproofs(true, &policy, drone_pos, &mut seeds);
            for job in self.residue.reproofs.values_mut() {
                job.done_wait = true;
            }
            for (_, job) in self.residue.firsts.iter_mut() {
                job.done_wait = true;
            }
            self.residue.done_entry = Some(DoneEntry {
                since: now,
                last: now,
                deferred: 0,
                forced,
                logged: None,
            });
        }
        let released = self.step_residue_jobs(&policy, &mut meter, drone_pos);
        self.residue.meter = Some((now, meter));
        self.residue.deferred = self.residue.unjudged();
        self.log_unobs_trail(&policy);
        let waiting = self.residue.done_waiting();
        let entry = self.residue.done_entry.as_mut().expect("an episode");
        let new_cycle = entry.deferred == 0 || entry.last != now;
        entry.last = now;
        if !released && waiting.0.is_empty() && waiting.1.is_empty() {
            self.end_done_entry(true);
            return false;
        }
        if new_cycle {
            entry.deferred += 1;
        }
        if !released && entry.logged.as_ref() != Some(&waiting) {
            let line = format_unobs_done_deferred_line(&waiting.0, &waiting.1);
            entry.logged = Some(waiting);
            self.unobs_line(line);
        }
        true
    }

    pub(super) fn unroutable_why(&self) -> &'static str {
        if self
            .residue
            .done_entry
            .as_ref()
            .is_some_and(|e| e.last == self.last_now)
        {
            "(DONE deferred: no live unretired cluster; residue proofs in progress)"
        } else {
            "(clusters live, no route)"
        }
    }

    pub(super) fn end_done_entry(&mut self, entered: bool) {
        let Some(entry) = self.residue.done_entry.take() else {
            return;
        };
        for job in self
            .residue
            .reproofs
            .values_mut()
            .chain(self.residue.firsts.iter_mut().map(|(_, j)| j))
        {
            job.done_wait = false;
        }
        if entry.deferred > 0 {
            let line = format_unobs_done_deferral_end_line(
                entry.deferred,
                entry.last.saturating_sub(entry.since),
                &entry.forced,
                entered,
            );
            self.unobs_line(line);
        }
    }

    pub(super) fn label_residue(
        &mut self,
        id: u64,
        cells: Vec<GVox>,
        proof: ResidueProof,
        inherited: Option<u64>,
        now: Timestamp,
    ) {
        let Some(c) = self
            .frontiers
            .clusters()
            .iter()
            .find(|c| c.id == id)
            .cloned()
        else {
            return;
        };
        let moved = self.frontiers.mark_residue(id);
        debug_assert!(moved, "a live cluster moves");
        self.residue.verdicts.remove(&id);
        let line = format_residue_label_line(&c, &proof, inherited);
        self.residue
            .records
            .insert(id, ResidueRecord::new(cells, proof, now));
        self.note_unobs_trail(id, TrailVerdict::Residue, &line);
        self.unobs_line(line);
    }

    fn release_residue(&mut self, id: u64, why: LiveVerdict, res: f32) {
        self.frontiers.release_residue(id);
        self.residue.records.remove(&id);
        let line = format_residue_release_line(id, &why, res);
        self.note_unobs_trail(id, TrailVerdict::released(&why), &line);
        self.residue.verdicts.insert(id, why);
        self.unobs_line(line);
        self.follow_release_trail(id, res);
    }

    fn follow_release_trail(&mut self, id: u64, res: f32) {
        let policy = self.residue_policy();
        let grid = &self.grid;
        let Some(v) = self.residue.verdicts.get(&id) else {
            return;
        };
        let held = TrailVerdict::of(v, &|w| witness_needs_front(grid, w, &policy));
        if let Some(line) = self.residue.trail.change(id, held, res) {
            self.unobs_trail_line(line);
        }
    }

    fn note_unobs_trail(&mut self, id: u64, v: TrailVerdict, line: &str) {
        self.residue.trail.note(id, v, line);
    }

    pub(super) fn log_done_residue(&mut self) {
        if self.frontiers.residue().is_empty() {
            return;
        }
        let line = format_residue_done_line(self.frontiers.residue());
        self.unobs_line(line);
    }
}
