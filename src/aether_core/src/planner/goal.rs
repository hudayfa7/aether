use super::*;

/// Metres (3D, inclusive) between approaches for a live cluster to succeed a dead target.
pub(super) const SUCCESSOR_M: f32 = 1.5;
/// Metres between centroids for a pure id re-mint, whose approach may jump between arms.
pub(super) const SUCCESSOR_CENTROID_M: f32 = 0.6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct TargetRef {
    pub(super) id: u64,
    pub(super) approach: [f32; 3],
    pub(super) centroid: [f32; 3],
}

impl TargetRef {
    pub(super) fn of(c: &FrontierCluster) -> Self {
        TargetRef {
            id: c.id,
            approach: c.approach,
            centroid: c.centroid,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SuccessorCandidate {
    pub(super) id: u64,
    pub(super) approach: [f32; 3],
    pub(super) d_approach: f32,
    pub(super) d_centroid: f32,
}

pub(super) fn successor_candidates(
    old: &TargetRef,
    clusters: &[FrontierCluster],
    eligible: impl Fn(&FrontierCluster) -> bool,
) -> Vec<SuccessorCandidate> {
    let mut out: Vec<SuccessorCandidate> = clusters
        .iter()
        .filter(|c| c.id != old.id && eligible(c))
        .map(|c| SuccessorCandidate {
            id: c.id,
            approach: c.approach,
            d_approach: dist3(c.approach, old.approach),
            d_centroid: dist3(c.centroid, old.centroid),
        })
        .filter(|s| s.d_approach <= SUCCESSOR_M || s.d_centroid <= SUCCESSOR_CENTROID_M)
        .collect();
    out.sort_by(|a, b| {
        a.d_approach
            .total_cmp(&b.d_approach)
            .then(a.d_centroid.total_cmp(&b.d_centroid))
            .then(a.id.cmp(&b.id))
    });
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn origin_goal_for(
    origin: [f32; 3],
    target: GoalTarget<'_>,
    grid: &VoxelGrid,
    rank: RankPolicy,
    bans: &BanView,
    margin: CorridorPolicy,
    grid_on: bool,
) -> Option<([f32; 3], GoalKind, Option<Via>)> {
    // The origin is no graph node: its id is never read back.
    let one = [(NodeId::MAX, origin)];
    let view_nodes = |p: [f32; 3]| -> ViewNodes {
        if grid.line_of_sight_reach(origin, p, rank.corridor.reach) {
            one.to_vec()
        } else {
            Vec::new()
        }
    };
    let (pick, _, via, _) = goal_search(
        target,
        &one,
        &one,
        view_nodes,
        |p| dist3(p, origin),
        grid_on.then_some(one.as_slice()),
        grid,
        rank,
        bans,
        margin,
        &mut crate::gridpath::Cache::default(),
    );
    pick.map(|(_, g, k)| (g, k, via))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GoalTarget<'a> {
    pub(super) approach: [f32; 3],
    pub(super) view: Option<([f32; 3], &'a [GVox])>,
    /// Members for the visibility bar; apart from `view` so dropping viewpoints keeps the bar.
    pub(super) vis: Option<&'a [GVox]>,
}

impl<'a> GoalTarget<'a> {
    pub(super) fn of(c: &'a FrontierCluster) -> Self {
        GoalTarget {
            approach: c.approach,
            view: Some((c.centroid, c.cells.as_slice())),
            vis: Some(c.cells.as_slice()),
        }
    }

    pub(super) fn approach_only(approach: [f32; 3]) -> Self {
        GoalTarget {
            approach,
            view: None,
            vis: None,
        }
    }

    pub(super) fn without_viewpoints(self) -> Self {
        GoalTarget { view: None, ..self }
    }
}

type ViewNodes = Vec<(NodeId, [f32; 3])>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GoalKind {
    Approach,
    Fallback,
    Viewpoint,
}

type GoalPick = Option<(NodeId, [f32; 3], GoalKind)>;

struct HopJudge<'g> {
    grid: &'g VoxelGrid,
    bans: &'g BanView,
    rule: CorridorPolicy,
    margin: CorridorPolicy,
    walks: usize,
    r_pick: GoalPick,
}

/// Keeps a goal only if a camera in its cell sees at least half the sampled members.
struct GoalVis<'g> {
    grid: &'g VoxelGrid,
    members: Option<Vec<GVox>>,
    reach: CorridorReach,
    memo: HashMap<GVox, bool>,
}

impl<'g> GoalVis<'g> {
    fn new(grid: &'g VoxelGrid, target: GoalTarget<'_>, rank: RankPolicy) -> Self {
        #[cfg(test)]
        let on = !(rank.vis_off || rank.parent_goal_rule || rank.gridpath_off);
        #[cfg(not(test))]
        let on = true;
        GoalVis {
            grid,
            members: target
                .vis
                .filter(|_| on)
                .map(crate::viewpoint::sample_members)
                .filter(|m| !m.is_empty()),
            reach: rank.corridor.reach,
            memo: HashMap::new(),
        }
    }

    fn sees(&mut self, p: [f32; 3]) -> bool {
        let Some(members) = self.members.as_deref() else {
            return true;
        };
        let res = self.grid.resolution();
        let cell = p.map(|v| (v / res).floor() as i32);
        let (grid, reach) = (self.grid, self.reach);
        *self.memo.entry(cell).or_insert_with(|| {
            #[cfg(test)]
            VIS_SCORED.with(|n| n.set(n.get() + 1));
            crate::viewpoint::goal_sees(grid, cell, members, reach).is_some()
        })
    }
}

struct SeeingFallbacks<'f> {
    all: &'f [[f32; 3]],
    next: usize,
    kept: Vec<[f32; 3]>,
}

impl SeeingFallbacks<'_> {
    fn get(&mut self, i: usize, vis: &mut GoalVis<'_>) -> Option<[f32; 3]> {
        while self.kept.len() <= i && self.next < self.all.len() {
            let c = self.all[self.next];
            self.next += 1;
            if vis.sees(c) {
                self.kept.push(c);
            }
        }
        self.kept.get(i).copied()
    }
}

impl HopJudge<'_> {
    fn judge(&mut self, id: NodeId, pos: [f32; 3], goal: [f32; 3], kind: GoalKind) -> GoalPick {
        self.walks += 1;
        if self.r_pick.is_none() {
            if !self.bans.hop_clear(self.grid, pos, goal, self.rule) {
                return None;
            }
            self.r_pick = Some((id, goal, kind));
        }
        self.bans
            .hop_clear(self.grid, pos, goal, self.margin)
            .then_some((id, goal, kind))
    }
}

/// Finds a cluster's goal; returns (pick, first rule-clear pick, grid-path via, deferred).
#[allow(clippy::too_many_arguments)]
fn goal_search(
    target: GoalTarget<'_>,
    pass_a: &[(NodeId, [f32; 3])],
    pass_b: &[(NodeId, [f32; 3])],
    view_nodes: impl Fn([f32; 3]) -> ViewNodes,
    nearest_node: impl Fn([f32; 3]) -> f32,
    grid_anchors: Option<&[(NodeId, [f32; 3])]>,
    grid: &VoxelGrid,
    rank: RankPolicy,
    bans: &BanView,
    margin: CorridorPolicy,
    cache: &mut crate::gridpath::Cache,
) -> (GoalPick, GoalPick, Option<Via>, bool) {
    let mut j = HopJudge {
        grid,
        bans,
        rule: rank.corridor,
        margin,
        walks: 0,
        r_pick: None,
    };
    #[cfg(test)]
    let grid_anchors = grid_anchors.filter(|_| !rank.gridpath_off);
    let mut via: Option<Via> = None;
    // A deferred grid-path pass ends the search: no answer, so viewpoints never pre-empt it.
    let mut deferred = false;
    let mut b_walks = 0;
    let mut vis = GoalVis::new(grid, target, rank);
    let pick = 'search: {
        let approach_ok = bans.goal_ok(target.approach) && vis.sees(target.approach);
        if approach_ok {
            for &(id, pos) in pass_a.iter().take(ANCHOR_NODE_CAP) {
                if let Some(p) = j.judge(id, pos, target.approach, GoalKind::Approach) {
                    break 'search Some(p);
                }
            }
        }
        let fallbacks: Vec<[f32; 3]> = fallback_cells(target.approach, grid, rank)
            .into_iter()
            .filter(|&c| bans.goal_ok(c))
            .collect();
        let mut seeing = SeeingFallbacks {
            all: &fallbacks,
            next: 0,
            kept: Vec::new(),
        };
        let b_start = j.walks;
        for &(id, pos) in pass_b.iter().take(ANCHOR_NODE_CAP) {
            for k in 0..FALLBACK_WALKS_PER_NODE {
                let Some(cell) = seeing.get(k, &mut vis) else {
                    break;
                };
                if let Some(p) = j.judge(id, pos, cell, GoalKind::Fallback) {
                    b_walks = j.walks - b_start;
                    break 'search Some(p);
                }
            }
        }
        b_walks = j.walks - b_start;
        if j.r_pick.is_some() {
            break 'search j.r_pick;
        }
        #[cfg(test)]
        if rank.parent_goal_rule {
            break 'search None;
        }
        // Skip when pass_b is empty, so no fallback's visibility is scored with no node to judge.
        let mut k = FALLBACK_WALKS_PER_NODE;
        'b_prime: while !pass_b.is_empty() && j.walks - b_start < FALLBACK_WALK_BUDGET {
            let Some(cell) = seeing.get(k, &mut vis) else {
                break;
            };
            k += 1;
            for &(id, pos) in pass_b.iter().take(ANCHOR_NODE_CAP) {
                if j.walks - b_start >= FALLBACK_WALK_BUDGET {
                    break 'b_prime;
                }
                if let Some(p) = j.judge(id, pos, cell, GoalKind::Fallback) {
                    b_walks = j.walks - b_start;
                    break 'search Some(p);
                }
            }
        }
        b_walks = j.walks - b_start;
        if j.r_pick.is_some() {
            break 'search j.r_pick;
        }
        // gridpath::find searches only the first target's layer, so list only fallbacks on it.
        if let Some(anchors) = grid_anchors {
            let mut targets: Vec<([f32; 3], GoalKind)> = Vec::new();
            if approach_ok {
                targets.push((target.approach, GoalKind::Approach));
            }
            let first = targets
                .first()
                .map(|t| t.0)
                .or_else(|| seeing.get(0, &mut vis));
            if let Some(first) = first {
                let res = grid.resolution();
                let layer = |p: [f32; 3]| (p[2] / res).floor() as i32;
                let z = layer(first);
                for &c in &fallbacks {
                    if layer(c) == z && vis.sees(c) {
                        targets.push((c, GoalKind::Fallback));
                    }
                }
            }
            match grid_pick(anchors, &targets, grid, rank, bans, margin, cache) {
                GridPick::Found(id, goal, kind, v) => {
                    via = Some(v);
                    break 'search Some((id, goal, kind));
                }
                GridPick::Deferred => {
                    deferred = true;
                    break 'search None;
                }
                GridPick::NoPath => {}
            }
        }
        let Some((centroid, cells)) = target.view else {
            break 'search None;
        };
        let tried = crate::viewpoint::tried_viewpoints(
            centroid,
            cells,
            grid,
            rank.corridor.clearance_cells,
            rank.corridor.reach,
            rank.flight_band,
            &nearest_node,
            |p| bans.goal_ok(p),
            crate::viewpoint::VIEW_POINTS_MAX,
        );
        'c: for vp in &tried {
            for (id, pos) in view_nodes(vp.pos) {
                if j.walks >= GOAL_WALK_BUDGET {
                    break 'c;
                }
                if let Some(p) = j.judge(id, pos, vp.pos, GoalKind::Viewpoint) {
                    break 'search Some(p);
                }
            }
        }
        if j.r_pick.is_some() {
            break 'search j.r_pick;
        }
        if let Some(anchors) = grid_anchors {
            let targets: Vec<([f32; 3], GoalKind)> = tried
                .iter()
                .map(|vp| (vp.pos, GoalKind::Viewpoint))
                .collect();
            match grid_pick(anchors, &targets, grid, rank, bans, margin, cache) {
                GridPick::Found(id, goal, kind, v) => {
                    via = Some(v);
                    break 'search Some((id, goal, kind));
                }
                GridPick::Deferred => deferred = true,
                GridPick::NoPath => {}
            }
        }
        None
    };
    #[cfg(test)]
    S38_LAST_WALKS.with(|w| w.set((j.walks, b_walks)));
    let _ = b_walks;
    (pick, j.r_pick, via, deferred)
}

#[allow(clippy::too_many_arguments)]
fn grid_pick(
    anchors: &[(NodeId, [f32; 3])],
    targets: &[([f32; 3], GoalKind)],
    grid: &VoxelGrid,
    rank: RankPolicy,
    bans: &BanView,
    margin: CorridorPolicy,
    cache: &mut crate::gridpath::Cache,
) -> GridPick {
    if targets.is_empty() || anchors.is_empty() {
        return GridPick::NoPath;
    }
    let q = crate::gridpath::Query {
        grid,
        rule: rank.corridor,
        margin,
        flight_band: rank.flight_band,
        blocks: &bans.block_cells,
    };
    let pts: Vec<[f32; 3]> = anchors.iter().map(|a| a.1).collect();
    let tg: Vec<[f32; 3]> = targets.iter().map(|t| t.0).collect();
    #[cfg(test)]
    let t0 = std::time::Instant::now();
    let found = crate::gridpath::find_cached(&q, &pts, &tg, |w| bans.goal_ok(w), cache);
    #[cfg(test)]
    GP_CALL_MS.with(|v| v.borrow_mut().push(t0.elapsed().as_secs_f64() * 1e3));
    match found {
        crate::gridpath::Outcome::Found(p) => {
            let (goal, kind) = targets[p.target];
            GridPick::Found(anchors[p.anchor].0, goal, kind, p.via)
        }
        crate::gridpath::Outcome::NoPath => GridPick::NoPath,
        crate::gridpath::Outcome::Deferred => GridPick::Deferred,
    }
}

enum GridPick {
    /// The final approach: (anchor, goal, the goal's pass, its waypoints).
    Found(NodeId, [f32; 3], GoalKind, Via),
    NoPath,
    /// Not searched: the ranking's grid-path budget was already spent.
    Deferred,
}

#[cfg(test)]
thread_local! {
    pub(super) static GP_CALL_MS: std::cell::RefCell<Vec<f64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    pub(super) static S38_LAST_WALKS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
thread_local! {
    pub(super) static VIS_SCORED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn choose_goal(
    target: GoalTarget<'_>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    reachable: &HashSet<NodeId>,
    bans: &BanView,
) -> Option<AnchorChoice> {
    choose_goal_cached(
        target,
        graph,
        grid,
        rank,
        reachable,
        bans,
        &mut crate::gridpath::Cache::default(),
    )
    .map(|(choice, _)| choice)
}

/// Cached [`choose_goal`]; `true` = the budget deferred a grid-path pass, so no answer.
pub(super) fn choose_goal_cached(
    target: GoalTarget<'_>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    reachable: &HashSet<NodeId>,
    bans: &BanView,
    cache: &mut crate::gridpath::Cache,
) -> Option<(AnchorChoice, bool)> {
    let nodes = goal_nodes(target.approach, graph, reachable, |id| {
        !bans.node_banned(graph, id)
    });
    if nodes.is_empty() {
        return None;
    }
    let (pick, r_pick, first, via, deferred) =
        goal_rule(target, &nodes, graph, grid, rank, bans, true, cache, |_| {
            true
        });
    cache.end_cluster();
    let choice = match pick {
        Some((anchor, goal, kind)) => AnchorChoice {
            anchor,
            goal: Some(goal),
            kind,
            r_tier: r_pick.filter(|&(a, g, _)| (a, g) != (anchor, goal)),
            via,
        },
        None => AnchorChoice {
            anchor: first,
            goal: None,
            kind: GoalKind::Approach,
            r_tier: None,
            via: None,
        },
    };
    Some((choice, deferred))
}

pub(super) fn goal_nodes(
    approach: [f32; 3],
    graph: &TopologicalGraph,
    reachable: &HashSet<NodeId>,
    eligible: impl Fn(NodeId) -> bool,
) -> Vec<(NodeId, [f32; 3])> {
    let mut v: Vec<(f32, NodeId, [f32; 3])> = reachable
        .iter()
        .filter(|&&id| eligible(id))
        .filter_map(|&id| {
            let p = graph.position(id)?;
            let (dx, dy, dz) = (p.x - approach[0], p.y - approach[1], p.z - approach[2]);
            Some(((dx * dx + dy * dy + dz * dz).sqrt(), id, [p.x, p.y, p.z]))
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    v.into_iter().map(|(_, id, p)| (id, p)).collect()
}

#[allow(clippy::too_many_arguments)]
fn goal_rule(
    target: GoalTarget<'_>,
    nodes: &[(NodeId, [f32; 3])],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    bans: &BanView,
    grid_on: bool,
    cache: &mut crate::gridpath::Cache,
    anchor_ok: impl Fn(NodeId) -> bool,
) -> GoalRuled {
    let approach = target.approach;
    #[cfg(test)]
    let los_reach = if rank.parent_goal_rule {
        CorridorReach::Window
    } else {
        rank.corridor.reach
    };
    #[cfg(not(test))]
    let los_reach = rank.corridor.reach;
    let mut preferred: Vec<(NodeId, [f32; 3])> = Vec::with_capacity(ANCHOR_NODE_CAP);
    let mut others: Vec<(NodeId, [f32; 3])> = Vec::with_capacity(ANCHOR_NODE_CAP);
    for &(id, pos) in nodes {
        if preferred.len() == ANCHOR_NODE_CAP {
            break;
        }
        if grid.line_of_sight_reach(pos, approach, los_reach) {
            preferred.push((id, pos));
        } else if others.len() < ANCHOR_NODE_CAP {
            others.push((id, pos));
        }
    }
    let order: Vec<(NodeId, [f32; 3])> = preferred
        .into_iter()
        .chain(others)
        .take(ANCHOR_NODE_CAP)
        .collect();
    let first = order.first().map_or(nodes[0].0, |n| n.0);
    let pass_a: Vec<(NodeId, [f32; 3])> = nodes
        .iter()
        .take(ANCHOR_NODE_CAP)
        .copied()
        .filter(|&(id, _)| anchor_ok(id))
        .collect();
    let pass_b: Vec<(NodeId, [f32; 3])> =
        order.into_iter().filter(|&(id, _)| anchor_ok(id)).collect();
    let view_nodes = |p: [f32; 3]| -> ViewNodes {
        let mut v: Vec<(f32, NodeId, [f32; 3])> =
            nodes.iter().map(|&(id, q)| (dist3(p, q), id, q)).collect();
        let by_dist = |a: &(f32, NodeId, [f32; 3]), b: &(f32, NodeId, [f32; 3])| {
            a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
        };
        if v.len() > VIEW_LOS_NODES {
            v.select_nth_unstable_by(VIEW_LOS_NODES - 1, by_dist);
            v.truncate(VIEW_LOS_NODES);
        }
        v.sort_by(by_dist);
        v.into_iter()
            .filter(|&(_, _, q)| grid.line_of_sight_reach(q, p, los_reach))
            .map(|(_, id, q)| (id, q))
            .take(ANCHOR_NODE_CAP)
            .filter(|&(id, _)| anchor_ok(id))
            .collect()
    };
    let nearest_node = |p: [f32; 3]| nearest_node_dist(nodes, approach, p);
    let margin = graph.margin_policy(rank.corridor);
    let anchors: Vec<(NodeId, [f32; 3])> = if grid_on {
        nodes
            .iter()
            .copied()
            .filter(|&(id, _)| anchor_ok(id))
            .collect()
    } else {
        Vec::new()
    };
    let (pick, r_pick, via, deferred) = goal_search(
        target,
        &pass_a,
        &pass_b,
        view_nodes,
        nearest_node,
        grid_on.then_some(anchors.as_slice()),
        grid,
        rank,
        bans,
        margin,
        cache,
    );
    (pick, r_pick, first, via, deferred)
}

/// (choice, parent's pick, pass B's first node, grid-path approach, deferred by budget).
type GoalRuled = (GoalPick, GoalPick, NodeId, Option<Via>, bool);

pub(super) fn banned_anchor_goal(
    target: GoalTarget<'_>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    reachable: &HashSet<NodeId>,
    candidates: &HashSet<NodeId>,
    bans: &BanView,
) -> Option<(NodeId, [f32; 3])> {
    let nodes = goal_nodes(target.approach, graph, reachable, |_| true);
    if nodes.is_empty() || candidates.is_empty() {
        return None;
    }
    let keep_outs = BanView {
        block_cells: Vec::new(),
        ..bans.clone()
    };
    let target = match target.view {
        Some((centroid, _)) => {
            let positions = crate::viewpoint::candidate_positions(
                centroid,
                grid,
                rank.corridor.clearance_cells,
                rank.corridor.reach,
                rank.flight_band,
            );
            let examined = positions.iter().any(|&v| {
                candidates.iter().any(|&b| {
                    graph.position(b).is_some_and(|q| {
                        let key = (dist3(v, [q.x, q.y, q.z]), b);
                        nodes
                            .iter()
                            .filter(|&&(id, n)| (dist3(v, n), id) < key)
                            .take(VIEW_LOS_NODES)
                            .count()
                            < VIEW_LOS_NODES
                    })
                })
            });
            if examined {
                target
            } else {
                target.without_viewpoints()
            }
        }
        None => target,
    };
    let mut cache = crate::gridpath::Cache::default();
    goal_rule(
        target,
        &nodes,
        graph,
        grid,
        rank,
        &keep_outs,
        false,
        &mut cache,
        |id| candidates.contains(&id),
    )
    .0
    .map(|(b, g, _)| (b, g))
}

/// `nodes` must be sorted by distance to `pivot`; the triangle inequality ends the scan.
pub(super) fn nearest_node_dist(nodes: &[(NodeId, [f32; 3])], pivot: [f32; 3], p: [f32; 3]) -> f32 {
    let r = dist3(p, pivot);
    let mut best = f32::INFINITY;
    for &(_, q) in nodes {
        if dist3(q, pivot) - r > best + 1e-3 {
            break;
        }
        best = best.min(dist3(p, q));
    }
    best
}

pub(super) struct AnchorTable {
    pub(super) from: Option<NodeId>,
    pub(super) choices: HashMap<u64, AnchorChoice>,
    pub(super) deferred: Vec<u64>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_anchor_table(
    drone_pos: [f32; 3],
    frontiers: &FrontierSet,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    max_cluster_visits: u8,
    route_skip: &HashSet<u64>,
    skip_retired: &HashSet<u64>,
    rank: RankPolicy,
    bans: &BanView,
    first: &[u64],
    unjudged: &HashSet<u64>,
) -> AnchorTable {
    let from = if bans.is_empty() {
        route_start(drone_pos, graph, grid, rank.corridor)
    } else {
        route_start_where(drone_pos, graph, grid, rank.corridor, |id| {
            !bans.node_banned(graph, id)
        })
    };
    let mut choices = HashMap::new();
    let mut deferred = Vec::new();
    if let Some(from) = from {
        let reachable = reachable_from(graph, from);
        let mut cache = crate::gridpath::Cache::budgeted(crate::gridpath::GRIDPATH_RANK_BUDGET);
        let clusters = frontiers.clusters();
        let order = first
            .iter()
            .filter_map(|id| clusters.iter().find(|c| c.id == *id))
            .chain(clusters.iter().filter(|c| !first.contains(&c.id)));
        for cluster in order {
            if cluster.visits >= max_cluster_visits
                || skip_retired.contains(&cluster.id)
                || route_skip.contains(&cluster.id)
            {
                continue;
            }
            if unjudged.contains(&cluster.id) {
                continue;
            }
            match choose_goal_cached(
                GoalTarget::of(cluster),
                graph,
                grid,
                rank,
                &reachable,
                bans,
                &mut cache,
            ) {
                Some((_, true)) => deferred.push(cluster.id),
                Some((choice, false)) => {
                    choices.insert(cluster.id, choice);
                }
                None => {}
            }
        }
    }
    AnchorTable {
        from,
        choices,
        deferred,
    }
}
