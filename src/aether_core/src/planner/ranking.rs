use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn global_route_blocked(
    path: &VecDeque<NodeId>,
    drone_pos: [f32; 3],
    via: &[[f32; 3]],
    goal: Option<[f32; 3]>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
) -> bool {
    global_route_first_block(path, drone_pos, via, goal, graph, grid, policy, bans).is_some()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn global_route_first_block(
    path: &VecDeque<NodeId>,
    drone_pos: [f32; 3],
    via: &[[f32; 3]],
    goal: Option<[f32; 3]>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
) -> Option<RouteBlock> {
    if goal.is_some_and(|g| bans.banned(g)) {
        return Some(RouteBlock::BannedGoal);
    }
    if let Some(k) = via.iter().position(|&w| bans.banned(w)) {
        return Some(RouteBlock::BannedVia(k + 1));
    }
    let mut prev_pos = drone_pos;
    let mut prev_node: Option<NodeId> = None;
    let mut passed_through = false;
    for &id in path.iter() {
        let Some(p) = graph.position(id) else {
            return Some(RouteBlock::MissingNode(id));
        };
        let next = [p.x, p.y, p.z];
        if bans.node_banned(graph, id) {
            passed_through = true;
            continue;
        }
        let blocked = match prev_node {
            Some(a) if !passed_through => {
                (!graph.edge_admissible(a, id)).then_some(RouteBlock::Edge { from: a, to: id })
            }
            _ => (!grid.corridor_clear(prev_pos, next, policy)).then_some(RouteBlock::Leg {
                from: prev_node,
                to: id,
                a: prev_pos,
                b: next,
                passed: passed_through,
            }),
        };
        if blocked.is_some() {
            return blocked;
        }
        prev_pos = next;
        prev_node = Some(id);
        passed_through = false;
    }
    if let (Some(goal), false) = (goal, via.is_empty()) {
        let n = via.len() + 1;
        let mut a = prev_pos;
        for (k, &b) in via.iter().chain(std::iter::once(&goal)).enumerate() {
            if !grid.corridor_clear(a, b, policy) {
                return Some(RouteBlock::ApproachLeg {
                    to: k + 1,
                    of: n,
                    a,
                    b,
                });
            }
            a = b;
        }
    } else if let Some(goal) = goal {
        if !grid.corridor_clear(prev_pos, goal, policy) {
            return Some(RouteBlock::FinalHop {
                from: prev_node,
                a: prev_pos,
                goal,
                passed: passed_through,
            });
        }
    } else if passed_through {
        return Some(RouteBlock::TrailingBanned);
    }
    None
}

pub(super) fn pass_through_clear(
    path: &[NodeId],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
) -> bool {
    let pos = |id: NodeId| graph.position(id).map(|p| [p.x, p.y, p.z]);
    let mut prev: Option<[f32; 3]> = None;
    let mut passed_through = false;
    for &id in path {
        if bans.node_banned(graph, id) {
            passed_through = true;
            continue;
        }
        let Some(here) = pos(id) else {
            return false;
        };
        if passed_through {
            match prev {
                Some(from) if grid.corridor_clear(from, here, policy) => {}
                _ => return false,
            }
        }
        prev = Some(here);
        passed_through = false;
    }
    !passed_through
}

pub(super) fn ban_route_path(
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
    from: NodeId,
    to: NodeId,
) -> Option<Vec<NodeId>> {
    if bans.is_empty() {
        return graph.route_path(from, to);
    }
    let avoid = |n: NodeId| bans.node_banned(graph, n);
    let margin = graph.margin_policy(policy);
    let preferred = graph.preferred_path(from, to);
    if preferred
        .as_ref()
        .is_some_and(|p| pass_through_clear(p, graph, grid, margin, bans))
    {
        return preferred;
    }
    if let Some(p) = graph.preferred_path_avoiding(from, to, avoid) {
        return Some(p);
    }
    if let Some(p) = preferred.or_else(|| graph.shortest_path(from, to)) {
        if pass_through_clear(&p, graph, grid, policy, bans) {
            return Some(p);
        }
    }
    graph.admissible_path_avoiding(from, to, avoid)
}

pub(super) fn start_under(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    view: &BanView,
) -> Option<(NodeId, HashSet<NodeId>)> {
    let from = route_start_where(drone_pos, graph, grid, rank.corridor, |id| {
        !view.node_banned(graph, id)
    })?;
    Some((from, reachable_from(graph, from)))
}

pub(super) fn scorable_under(
    target: GoalTarget<'_>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    view: &BanView,
    start: Option<&(NodeId, HashSet<NodeId>)>,
) -> bool {
    let Some((from, reach)) = start else {
        return false;
    };
    choose_goal(target, graph, grid, rank, reach, view).is_some_and(|c| {
        routed_choice(&c, |anchor| {
            ban_route_path(graph, grid, rank.corridor, view, *from, anchor)
        })
        .is_some()
    })
}

pub(super) fn route_start(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
) -> Option<NodeId> {
    route_start_where(drone_pos, graph, grid, policy, |_| true)
}

pub(super) fn route_start_where(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    eligible: impl Fn(NodeId) -> bool,
) -> Option<NodeId> {
    let examined = route_start_examined(drone_pos, graph, eligible);
    let k = examined
        .iter()
        .position(|&(_, _, pos)| grid.corridor_clear(drone_pos, pos, policy))?;
    let (_, nearest, nearest_pos) = examined[k];
    let margin = graph.margin_policy(policy);
    if grid.corridor_clear(drone_pos, nearest_pos, margin) {
        return Some(nearest);
    }
    // Nodes before `nearest` fail the base rule, so the margin rule too.
    let component = reachable_from(graph, nearest);
    examined[k + 1..]
        .iter()
        .find(|&&(_, id, pos)| {
            component.contains(&id) && grid.corridor_clear(drone_pos, pos, margin)
        })
        .map(|&(_, id, _)| id)
        .or(Some(nearest))
}

pub(super) fn route_start_nearest_where(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    eligible: impl Fn(NodeId) -> bool,
) -> Option<NodeId> {
    route_start_examined(drone_pos, graph, eligible)
        .into_iter()
        .find(|&(_, _, pos)| grid.corridor_clear(drone_pos, pos, policy))
        .map(|(_, id, _)| id)
}

fn route_start_examined(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    eligible: impl Fn(NodeId) -> bool,
) -> Vec<(f32, NodeId, [f32; 3])> {
    let mut nodes: Vec<(f32, NodeId, [f32; 3])> = graph
        .node_ids()
        .filter(|&id| eligible(id) && !graph.stranded_replacement(id))
        .filter_map(|id| {
            let p = graph.position(id)?;
            let pos = [p.x, p.y, p.z];
            Some((dist3(drone_pos, pos), id, pos))
        })
        .collect();
    nodes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    nodes.truncate(ANCHOR_NODE_CAP);
    nodes
}

fn path_metres(graph: &TopologicalGraph, path: &[NodeId]) -> f32 {
    let mut cost = 0.0_f32;
    for pair in path.windows(2) {
        let a = graph.position(pair[0]).expect("path node exists");
        let b = graph.position(pair[1]).expect("path node exists");
        let (dx, dy, dz) = (b.x - a.x, b.y - a.y, b.z - a.z);
        cost += (dx * dx + dy * dy + dz * dz).sqrt();
    }
    cost
}

/// Total heading change (rad) the pilot pivots through; legs too short in xy add no turn.
pub(super) fn route_turns(drone_pos: [f32; 3], yaw: Option<f32>, via: &[[f32; 3]]) -> f32 {
    let mut heading: Option<f64> = yaw.filter(|y| y.is_finite()).map(f64::from);
    let mut prev = drone_pos;
    let mut total = 0.0_f64;
    for &v in via {
        let dx = f64::from(v[0]) - f64::from(prev[0]);
        let dy = f64::from(v[1]) - f64::from(prev[1]);
        prev = v;
        if !(dx.is_finite() && dy.is_finite()) || dx.hypot(dy) < f64::from(HEADING_MIN_XY_M) {
            continue;
        }
        let bearing = dy.atan2(dx);
        if let Some(h) = heading {
            total += principal_turn(bearing - h);
        }
        heading = Some(bearing);
    }
    total as f32
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct RouteEntry {
    pub(super) node: NodeId,
    pub(super) path: Vec<NodeId>,
    /// Flight metres: drone to entry, the path's edges, then anchor to goal.
    pub(super) route_m: f32,
    pub(super) turns: f32,
    pub(super) margin: bool,
    pub(super) preferred: bool,
}

impl RouteEntry {
    pub(super) fn cost(&self) -> f32 {
        self.route_m + RSTART_TURN_M_PER_RAD * self.turns
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn route_entry_via(
    drone_pos: [f32; 3],
    yaw: Option<f32>,
    ranked: &[NodeId],
    goal: [f32; 3],
    final_approach: Option<Via>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
    min_saving: f32,
) -> Option<(RouteEntry, RouteEntry)> {
    let (&start, &anchor) = (ranked.first()?, ranked.last()?);
    let a = graph.position(anchor)?;
    let hop = route_metres(0.0, [a.x, a.y, a.z], goal, final_approach.as_ref());
    let approach_pts: &[[f32; 3]] = match &final_approach {
        Some(v) => v.points(),
        None => &[],
    };
    let margin = graph.margin_policy(policy);
    let entry = |path: Vec<NodeId>| -> Option<RouteEntry> {
        let via: Vec<[f32; 3]> = path
            .iter()
            .map(|&id| graph.position(id).map(|p| [p.x, p.y, p.z]))
            .chain(approach_pts.iter().map(|&p| Some(p)))
            .chain(std::iter::once(Some(goal)))
            .collect::<Option<_>>()?;
        Some(RouteEntry {
            node: *path.first()?,
            route_m: dist3(drone_pos, via[0]) + path_metres(graph, &path) + hop,
            turns: route_turns(drone_pos, yaw, &via),
            margin: grid.corridor_clear(drone_pos, via[0], margin),
            preferred: path.windows(2).all(|w| graph.edge_preferred(w[0], w[1]))
                && pass_through_clear(&path, graph, grid, margin, bans),
            path,
        })
    };
    let ranked_entry = entry(ranked.to_vec())?;
    let mut candidates = vec![ranked_entry.clone()];
    for (_, id, pos) in route_start_examined(drone_pos, graph, |n| !bans.node_banned(graph, n)) {
        // A moved start's leg is no graph edge, so it must cross only observed-free space.
        if id == start || !grid.corridor_clear_observed(drone_pos, pos, policy) {
            continue;
        }
        if let Some(path) = ban_route_path(graph, grid, policy, bans, id, anchor) {
            candidates.extend(entry(path).filter(|e| e.preferred || !ranked_entry.preferred));
        }
    }
    let tier = candidates.iter().any(|c| c.margin);
    let mut best: Option<&RouteEntry> = None;
    for c in candidates.iter().filter(|c| c.margin || !tier) {
        if best.is_none_or(|b| c.cost() < b.cost()) {
            best = Some(c);
        }
    }
    let best = best?;
    let keep = (ranked_entry.margin || !tier) && ranked_entry.cost() - best.cost() <= min_saving;
    let chosen = if keep { &ranked_entry } else { best }.clone();
    Some((chosen, ranked_entry))
}

/// `Unroutable` (clusters left, no route) must never read as `NoClusters` (exploration done).
#[derive(Debug, PartialEq)]
pub(super) enum RouteOutcome {
    Route {
        path: VecDeque<NodeId>,
        cluster: u64,
        approach: [f32; 3],
        via: Option<Via>,
    },
    NoClusters,
    Unroutable,
}

/// (node, its position, the vertex its leg is refused to, that leg's first blocking cell).
pub(super) type HeldLeg = (NodeId, [f32; 3], [f32; 3], [i32; 3]);

pub(super) fn passed_after_head(
    path: &VecDeque<NodeId>,
    graph: &TopologicalGraph,
    bans: &BanView,
) -> usize {
    path.iter()
        .skip(1)
        .take_while(|&&id| bans.node_banned(graph, id))
        .count()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct AnchorChoice {
    pub(super) anchor: NodeId,
    /// `None` = shell-blocked: no examined reachable node has a clear hop to any goal.
    pub(super) goal: Option<[f32; 3]>,
    pub(super) kind: GoalKind,
    pub(super) r_tier: Option<(NodeId, [f32; 3], GoalKind)>,
    pub(super) via: Option<Via>,
}

impl AnchorChoice {
    pub(super) fn kind_of(&self, goal: [f32; 3]) -> Option<GoalKind> {
        if self.goal == Some(goal) {
            Some(self.kind)
        } else {
            self.r_tier.filter(|r| r.1 == goal).map(|r| r.2)
        }
    }
}

pub(super) fn reachable_from(graph: &TopologicalGraph, from: NodeId) -> HashSet<NodeId> {
    graph.reachable_from(from)
}

pub(super) fn anchorable_only_beyond_inadmissible(
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    from: Option<NodeId>,
    target: GoalTarget<'_>,
    bans: &BanView,
) -> bool {
    let Some(from) = from else {
        return false;
    };
    let admissible = reachable_from(graph, from);
    let mut beyond: HashSet<NodeId> = HashSet::new();
    let mut seen: HashSet<NodeId> = HashSet::from([from]);
    let mut queue: VecDeque<NodeId> = VecDeque::from([from]);
    while let Some(id) = queue.pop_front() {
        for edge in graph.edges(id) {
            if seen.insert(edge.to) {
                if !admissible.contains(&edge.to) {
                    beyond.insert(edge.to);
                }
                queue.push_back(edge.to);
            }
        }
    }
    !beyond.is_empty()
        && choose_goal(target, graph, grid, rank, &beyond, bans).is_some_and(|c| c.goal.is_some())
}

pub(super) fn anchorable_only_out_of_view(
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    from: Option<NodeId>,
    target: GoalTarget<'_>,
    bans: &BanView,
) -> bool {
    let Some(from) = from else {
        return false;
    };
    if target.vis.is_none() {
        return false;
    }
    let reach = reachable_from(graph, from);
    let blind = GoalTarget {
        vis: None,
        ..target
    };
    choose_goal(blind, graph, grid, rank, &reach, bans).is_some_and(|c| c.goal.is_some())
}

pub(super) fn fallback_cells(
    approach: [f32; 3],
    grid: &VoxelGrid,
    rank: RankPolicy,
) -> Vec<[f32; 3]> {
    let res = grid.resolution();
    let center = [
        (approach[0] / res).floor() as i32,
        (approach[1] / res).floor() as i32,
        (approach[2] / res).floor() as i32,
    ];
    let reach = (rank.arrival_radius / res).ceil() as i32;
    let mut candidates: Vec<(f32, [i32; 3])> = Vec::new();
    for dx in -reach..=reach {
        for dy in -reach..=reach {
            for dz in -reach..=reach {
                let gv = [center[0] + dx, center[1] + dy, center[2] + dz];
                let state = match rank.corridor.reach {
                    CorridorReach::Window => grid.get_voxel_world(gv),
                    CorridorReach::Remembered => grid.remembered_state(gv),
                };
                if gv == center || state != Some(FREE) {
                    continue;
                }
                let c = [
                    (gv[0] as f32 + 0.5) * res,
                    (gv[1] as f32 + 0.5) * res,
                    (gv[2] as f32 + 0.5) * res,
                ];
                if let Some((lo, hi)) = rank.flight_band {
                    if !(lo..=hi).contains(&c[2]) {
                        continue;
                    }
                }
                let (ex, ey, ez) = (c[0] - approach[0], c[1] - approach[1], c[2] - approach[2]);
                let dist = (ex * ex + ey * ey + ez * ez).sqrt();
                if dist >= rank.arrival_radius {
                    continue;
                }
                if grid.occupied_within(gv, rank.corridor.clearance_cells, rank.corridor.reach) {
                    continue;
                }
                candidates.push((dist, gv));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    candidates
        .into_iter()
        .map(|(_, gv)| {
            [
                (gv[0] as f32 + 0.5) * res,
                (gv[1] as f32 + 0.5) * res,
                (gv[2] as f32 + 0.5) * res,
            ]
        })
        .collect()
}

type RoutedChoice = (Vec<NodeId>, NodeId, [f32; 3], Option<Via>);

fn routed_choice(
    choice: &AnchorChoice,
    mut path_to: impl FnMut(NodeId) -> Option<Vec<NodeId>>,
) -> Option<RoutedChoice> {
    let goal = choice.goal?;
    path_to(choice.anchor)
        .map(|p| (p, choice.anchor, goal, choice.via))
        .or_else(|| {
            choice
                .r_tier
                .and_then(|(anchor, g, _)| path_to(anchor).map(|p| (p, anchor, g, None)))
        })
}

/// Routes to the unretired cluster with the most cells per route metre (ties: smaller id).
#[allow(clippy::too_many_arguments)]
pub(super) fn rank_clusters(
    table: &AnchorTable,
    frontiers: &FrontierSet,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
    max_cluster_visits: u8,
    route_skip: &HashSet<u64>,
    skip_retired: &HashSet<u64>,
    shell_blocked: &mut Vec<u64>,
    scored: &mut Vec<u64>,
    unrouted: &mut Vec<(u64, AnchorChoice)>,
) -> RouteOutcome {
    let mut any_unretired = false;
    type Best = (f32, VecDeque<NodeId>, u64, [f32; 3], Option<Via>);
    let mut best: Option<Best> = None;
    let mut paths: HashMap<NodeId, Option<Vec<NodeId>>> = HashMap::new();
    for cluster in frontiers.clusters() {
        if cluster.visits >= max_cluster_visits || skip_retired.contains(&cluster.id) {
            continue;
        }
        any_unretired = true;
        if route_skip.contains(&cluster.id) {
            continue;
        }
        let Some(from) = table.from else {
            continue;
        };
        let Some(choice) = table.choices.get(&cluster.id) else {
            continue;
        };
        if choice.goal.is_none() {
            shell_blocked.push(cluster.id);
            continue;
        }
        let routed = routed_choice(choice, |anchor| {
            paths
                .entry(anchor)
                .or_insert_with(|| ban_route_path(graph, grid, policy, bans, from, anchor))
                .clone()
        });
        let Some((path, anchor, goal, via)) = routed else {
            // Only bans can leave a goal unreached: the anchor comes from the reachable set.
            unrouted.push((cluster.id, *choice));
            continue;
        };
        scored.push(cluster.id);
        let anchor_pos = graph.position(anchor).expect("anchor exists");
        let cost = route_metres(
            path_metres(graph, &path),
            [anchor_pos.x, anchor_pos.y, anchor_pos.z],
            goal,
            via.as_ref(),
        );
        let score = if cost == 0.0 {
            f32::INFINITY
        } else {
            cluster.cells.len() as f32 / cost
        };
        let is_better = match &best {
            None => true,
            Some((best_score, ..)) => score > *best_score,
        };
        if is_better {
            best = Some((score, VecDeque::from(path), cluster.id, goal, via));
        }
    }
    if !any_unretired {
        return RouteOutcome::NoClusters;
    }
    match best {
        Some((_, path, cluster, approach, via)) => RouteOutcome::Route {
            path,
            cluster,
            approach,
            via,
        },
        None => RouteOutcome::Unroutable,
    }
}

pub(super) fn route_metres(
    path_m: f32,
    anchor: [f32; 3],
    goal: [f32; 3],
    via: Option<&Via>,
) -> f32 {
    path_m + via.map_or_else(|| dist3(anchor, goal), |v| v.metres)
}

/// Counts (live, retired) clusters; retired is a subset of live.
pub(super) fn live_retired_counts(
    frontiers: &FrontierSet,
    max_visits: u8,
    skip_retired: &HashSet<u64>,
) -> (usize, usize) {
    let clusters = frontiers.clusters();
    let live = clusters.len();
    // Must match the retirement test in `rank_clusters`.
    let retired = clusters
        .iter()
        .filter(|c| c.visits >= max_visits || skip_retired.contains(&c.id))
        .count();
    (live, retired)
}

pub(super) fn retired_ids(
    frontiers: &FrontierSet,
    max_visits: u8,
    skip_retired: &HashSet<u64>,
) -> Vec<u64> {
    frontiers
        .clusters()
        .iter()
        .filter(|c| c.visits >= max_visits || skip_retired.contains(&c.id))
        .map(|c| c.id)
        .collect()
}

pub(super) fn done_retired_note(retired: usize) -> &'static str {
    if retired > 0 {
        " — retired clusters remain — NOT completion evidence"
    } else {
        ""
    }
}
