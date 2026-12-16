use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn format_replacement_line(
    banned: NodeId,
    w: NodeId,
    pick: &ReplacementPick,
    dist_m: f32,
    site: &str,
    prev: LegEnd,
    next: LegEnd,
    cell: [i32; 3],
    joined: &[NodeId],
) -> String {
    let joined = match joined {
        [] => String::new(),
        [n] => format!("; joined to node {n}"),
        ns => format!(
            "; joined to nodes {}",
            ns.iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    format!(
        "[AETHER] GLOBAL: banned node {banned} replaced by node {w} at ({:.2}, {:.2}, {:.2}) ({}, {}, \
         {dist_m:.2} m from it) in {site} — its pass-through leg {} → {} is refused (first blocking \
         cell ({}, {}, {})){joined}",
        pick.at[0],
        pick.at[1],
        pick.at[2],
        if pick.reuse.is_some() {
            "reused"
        } else {
            "minted"
        },
        if pick.margin {
            "legs clear R+1"
        } else {
            "legs clear R only"
        },
        prev.describe(),
        next.describe(),
        cell[0],
        cell[1],
        cell[2]
    )
}

pub(super) fn format_exit_reselect_uncounted_line(
    cluster: u64,
    count: u32,
    uncounted: u32,
) -> String {
    format!(
        "[AETHER] GLOBAL: final-approach re-selection of cluster {cluster} not counted toward \
         RESELECT_CAP — a re-route caused only by a final-approach geometry discovery re-selected \
         the route's own cluster ({count} of {RESELECT_CAP} selections since its last arrival; \
         {uncounted} of {RESELECT_EXIT_CAP} uncounted in its lineage)"
    )
}

pub(super) fn format_exit_reselect_spent_line(cluster: u64, count: u32) -> String {
    format!(
        "[AETHER] GLOBAL: final-approach re-selection of cluster {cluster} counted toward \
         RESELECT_CAP — its lineage's {RESELECT_EXIT_CAP} uncounted final-approach re-selections \
         are spent ({count} of {RESELECT_CAP} selections since its last arrival)"
    )
}

pub(super) fn format_reselect_uncounted_line(cluster: u64, count: u32, uncounted: u32) -> String {
    format!(
        "[AETHER] GLOBAL: re-selection of cluster {cluster} not counted toward RESELECT_CAP — a \
         re-route forced only by bans / rings re-selected the route's own cluster ({count} of \
         {RESELECT_CAP} selections since its last arrival; {uncounted} of {RESELECT_CAP} uncounted)"
    )
}

pub(super) fn format_reselect_spent_line(cluster: u64, count: u32) -> String {
    format!(
        "[AETHER] GLOBAL: re-selection of cluster {cluster} counted toward RESELECT_CAP — its \
         {RESELECT_CAP} uncounted ban / ring re-selections / leave refunds since its last arrival \
         are spent ({count} of {RESELECT_CAP} selections since its last arrival)"
    )
}

pub(super) fn format_brake_reselect_uncounted_line(
    cluster: u64,
    count: u32,
    uncounted: u32,
) -> String {
    format!(
        "[AETHER] GLOBAL: brake re-selection of cluster {cluster} not counted toward RESELECT_CAP \
         — the brake before a turn re-selected the route's own cluster ({count} of {RESELECT_CAP} \
         selections since its last arrival; {uncounted} of {RESELECT_CAP} uncounted)"
    )
}

pub(super) fn format_leave_refund_line(
    cluster: u64,
    arm: LeaveArm,
    to: Option<u64>,
    count: u32,
    uncounted: u32,
) -> String {
    let why = match arm {
        LeaveArm::Brake => "a brake before a turn",
        LeaveArm::Bans => "bans / rings",
    };
    let to = to.map_or_else(
        || "read Unroutable".to_string(),
        |y| format!("selected cluster {y}"),
    );
    format!(
        "[AETHER] GLOBAL: leave of cluster {cluster} refunded — a re-selection forced only by {why} \
         {to}; its last counted selection toward RESELECT_CAP is refunded ({count} of \
         {RESELECT_CAP} selections since its last arrival; {uncounted} of {RESELECT_CAP} uncounted)"
    )
}

pub(super) fn format_brake_reselect_spent_line(cluster: u64, count: u32) -> String {
    format!(
        "[AETHER] GLOBAL: brake re-selection of cluster {cluster} counted toward RESELECT_CAP — its \
         {RESELECT_CAP} uncounted brake re-selections / leave refunds since its last arrival are \
         spent ({count} of {RESELECT_CAP} selections since its last arrival)"
    )
}

pub(super) fn format_brake_line(
    speed: f32,
    head: BrakeHead,
    at: [f32; 3],
    source: BrakeSource,
    turn: Option<f64>,
    why: BrakeWhy,
    target: [f32; 3],
) -> String {
    let head = match head {
        BrakeHead::Node(n) => n.to_string(),
        BrakeHead::Waypoint(k) => format!("waypoint {k}"),
        BrakeHead::Goal => "goal".to_string(),
    };
    let source = match source {
        BrakeSource::Pop => "pop",
        BrakeSource::RouteStart => "route start",
        BrakeSource::NewHead => "new head",
    };
    let turn = turn.map_or_else(
        || "no bearing".to_string(),
        |d| format!("{d:.0} deg off the motion"),
    );
    let why = match why {
        BrakeWhy::Refused { cell, stop } => format!(
            "its leg is corridor-blocked at cell ({}, {}, {}) from the stop point ({:.2}, {:.2}, \
             {:.2}) ({:.2} m ahead)",
            cell[0], cell[1], cell[2], stop.at[0], stop.at[1], stop.at[2], stop.offset
        ),
        BrakeWhy::Turn => format!(
            "its bearing is >= {BRAKE_TURN_DEG:.0} deg off the motion above {BRAKE_TURN_MPS:.1} m/s"
        ),
        BrakeWhy::Reversal => format!(
            "a route start >= {START_REVERSAL_DEG:.0} deg off the motion is never installed above \
             {BRAKE_TURN_MPS:.1} m/s"
        ),
    };
    format!(
        "[AETHER] GLOBAL: braking before turn (v={speed:.2} m/s, head {head} at ({:.2}, {:.2}, \
         {:.2}), {source}, {turn}) — {why}; brake target ({:.2}, {:.2}, {:.2}) held while v > \
         {BRAKE_RELEASE_MPS:.2} m/s (at most {:.1} s), then the route is re-selected from the \
         near-stationary pose",
        at[0],
        at[1],
        at[2],
        target[0],
        target[1],
        target[2],
        BRAKE_MAX_NS as f64 * 1e-9
    )
}

pub(super) fn format_brake_release_line(
    cycles: u32,
    waited: Timestamp,
    why: BrakeRelease,
) -> String {
    let why = match why {
        BrakeRelease::Slowed(v) => format!("v={v:.2} m/s <= {BRAKE_RELEASE_MPS:.2} m/s"),
        BrakeRelease::Bound(v) => format!(
            "the {:.1} s bound (v={v:.2} m/s)",
            BRAKE_MAX_NS as f64 * 1e-9
        ),
        BrakeRelease::NoVelocity => format!(
            "the {:.1} s bound (no velocity reading)",
            BRAKE_MAX_NS as f64 * 1e-9
        ),
    };
    format!(
        "[AETHER] GLOBAL: brake released after {cycles} cycles ({:.2} s) — {why}; re-selecting \
         from the near-stationary pose",
        waited as f64 * 1e-9
    )
}

pub(super) fn format_successor_adopted_line(
    old: u64,
    s: &SuccessorCandidate,
    hops: usize,
    goal: [f32; 3],
    goal_kind: GoalKind,
    count: u32,
) -> String {
    let kind = if s.d_centroid <= SUCCESSOR_CENTROID_M {
        "pure id re-mint"
    } else {
        "successor"
    };
    let goal_note = match goal_kind {
        GoalKind::Approach => String::new(),
        GoalKind::Viewpoint => format!(
            ", a viewpoint {:.2} m from the approach",
            dist3(goal, s.approach)
        ),
        GoalKind::Fallback => format!(
            ", a shell-clear fallback {:.2} m from the approach",
            dist3(goal, s.approach)
        ),
    };
    format!(
        "[AETHER] GLOBAL: successor adopted: cluster {old} → cluster {} ({kind}: approach \
         ({:.2}, {:.2}, {:.2}) {:.2} m from the old approach, centroid moved {:.2} m) — route kept \
         ({hops} hops left, no select_route), goal ({:.2}, {:.2}, {:.2}){goal_note}; re-selection \
         count {count} of {RESELECT_CAP} carried",
        s.id,
        s.approach[0],
        s.approach[1],
        s.approach[2],
        s.d_approach,
        s.d_centroid,
        goal[0],
        goal[1],
        goal[2],
    )
}

pub(super) fn format_dwell_start_line(
    cluster: u64,
    goal: [f32; 3],
    centroid: Option<[f32; 3]>,
    at_selection: Option<f32>,
) -> String {
    let facing = match centroid {
        Some(c) => format!(
            "facing the cluster (centroid ({:.2}, {:.2}, {:.2}))",
            c[0], c[1], c[2]
        ),
        None => "facing the cluster".to_string(),
    };
    let how = match at_selection {
        Some(d) => format!(
            " at its selection — the goal lies {d:.2} m away, within arrival_radius: no route \
             installed, no brake;"
        ),
        None => " —".to_string(),
    };
    format!(
        "[AETHER] GLOBAL: arrived at cluster {cluster}{how} dwelling {:.1} s at the goal ({:.2}, \
         {:.2}, {:.2}) {facing}; the visit is recorded when the dwell ends",
        ARRIVAL_DWELL_NS as f64 * 1e-9,
        goal[0],
        goal[1],
        goal[2],
    )
}

pub(super) fn format_dwell_successor_line(
    old: u64,
    s: &SuccessorCandidate,
    waited: Timestamp,
    count: u32,
) -> String {
    format!(
        "[AETHER] GLOBAL: dwell continues on cluster {} after {:.2} s — cluster {old} re-minted \
         (approach {:.2} m from the old, centroid moved {:.2} m): the same pocket, one dwell; \
         re-selection count {count} of {RESELECT_CAP} carried",
        s.id,
        waited as f64 * 1e-9,
        s.d_approach,
        s.d_centroid,
    )
}

pub(super) fn format_dwell_end_line(
    cluster: u64,
    waited: Timestamp,
    cycles: u32,
    faced: Timestamp,
    visits: Option<u8>,
    max_visits: u8,
) -> String {
    match visits {
        Some(v) if faced >= ARRIVAL_DWELL_NS => format!(
            "[AETHER] GLOBAL: dwell at cluster {cluster} complete after {:.2} s ({cycles} cycles, \
             {:.2} s facing the cluster) — visit recorded ({v} of {max_visits}); switching to LOCAL",
            waited as f64 * 1e-9,
            faced as f64 * 1e-9
        ),
        Some(v) => format!(
            "[AETHER] GLOBAL: dwell at cluster {cluster} complete after {:.2} s ({cycles} cycles) at \
             its bound — faced the cluster {:.2} s of {:.1} s (yaw within {DWELL_FACING_DEG:.0} deg \
             of its bearing, a member in view) — visit recorded ({v} of {max_visits}); switching to \
             LOCAL",
            waited as f64 * 1e-9,
            faced as f64 * 1e-9,
            ARRIVAL_DWELL_NS as f64 * 1e-9
        ),
        None => format!(
            "[AETHER] GLOBAL: dwell at cluster {cluster} ended after {:.2} s ({cycles} cycles) — the \
             cluster dissolved under observation (no visit); switching to LOCAL",
            waited as f64 * 1e-9
        ),
    }
}

pub(super) fn format_dwell_labelled_line(cluster: u64, waited: Timestamp, cycles: u32) -> String {
    format!(
        "[AETHER] GLOBAL: dwell at cluster {cluster} ended after {:.2} s ({cycles} cycles) — the \
         cluster was labelled unobservable residue (no visit); switching to LOCAL",
        waited as f64 * 1e-9
    )
}

pub(super) fn format_dwell_unseen_line(
    cluster: u64,
    waited: Timestamp,
    cycles: u32,
    yaw_cycles: u32,
    seen_cycles: u32,
) -> String {
    format!(
        "[AETHER] GLOBAL: dwell at cluster {cluster} unseen after {:.2} s ({cycles} cycles) at its \
         bound — never faced the cluster with a member in view (yaw within {DWELL_FACING_DEG:.0} deg \
         of its bearing on {yaw_cycles} cycles, a member in the camera's view on {seen_cycles}) — \
         no visit recorded; one stall on its region; switching to LOCAL",
        waited as f64 * 1e-9,
    )
}

pub(super) fn format_ledger_arrival_line(
    cluster: u64,
    anchor: [f32; 3],
    v: u8,
    max_visits: u8,
) -> String {
    format!(
        "[AETHER] LEDGER: region at ({:.2}, {:.2}, {:.2}) — arrival {v} of {max_visits} \
         (cluster {cluster}; the region's count carries across re-mints)",
        anchor[0], anchor[1], anchor[2],
    )
}

pub(super) fn format_ledger_retired_line(
    cluster: u64,
    anchor: [f32; 3],
    v: u8,
    arrived: u64,
) -> String {
    let written = if arrived == cluster {
        String::new()
    } else {
        format!("the region's count written back from the arrival at cluster {arrived}; ")
    };
    format!(
        "[AETHER] cluster retired: region-visits {v} arrivals at ({:.2}, {:.2}, {:.2}) — cluster \
         {cluster} leaves GLOBAL ranking, with every cluster minted within {LEDGER_MATCH_M:.1} m of \
         it ({written}bounded fate; a DONE with retired > 0 is NOT completion evidence)",
        anchor[0], anchor[1], anchor[2],
    )
}

pub(super) fn format_ledger_stall_line(cluster: u64, anchor: [f32; 3], n: u8) -> String {
    format!(
        "[AETHER] LEDGER: region at ({:.2}, {:.2}, {:.2}) — stall {n} of {RESELECT_CAP} since its \
         last arrival (cluster {cluster}; counted across re-mints)",
        anchor[0], anchor[1], anchor[2],
    )
}

pub(super) fn format_skin_mark_line(cluster: u64, anchor: [f32; 3]) -> String {
    format!(
        "[AETHER] LEDGER: region at ({:.2}, {:.2}, {:.2}) — unseen dwell recorded (cluster {cluster}; \
         carried across re-mints): SKIN-V — its clusters' residue witnesses must also pass the VIS bar \
         until an arrival there",
        anchor[0], anchor[1], anchor[2],
    )
}

pub(super) fn format_skin_clear_line(cluster: u64, anchor: [f32; 3], n: usize) -> String {
    format!(
        "[AETHER] LEDGER: region at ({:.2}, {:.2}, {:.2}) — unseen mark cleared by the arrival \
         (cluster {cluster}; {n} mark{}): SKIN-V — U3's letter there again (no VIS bar)",
        anchor[0],
        anchor[1],
        anchor[2],
        if n == 1 { "" } else { "s" },
    )
}

pub(super) fn format_ledger_stall_backstop_line(anchor: [f32; 3], n: u8, ids: &[u64]) -> String {
    format!(
        "[AETHER] WARN: region stall backstop — region at ({:.2}, {:.2}, {:.2}) stalled {n}x without \
         an arrival (across re-mints); skipping its cluster{} {} for their lifetime, and every \
         cluster minted within {LEDGER_MATCH_M:.1} m of it (the region retires after \
         {SKIP_RETIRE_RANKS} rankings that skip it), and re-ranking",
        anchor[0],
        anchor[1],
        anchor[2],
        if ids.len() == 1 { "" } else { "s" },
        format_id_list(ids)
    )
}

pub(super) fn format_ledger_stall_retired_line(
    anchor: [f32; 3],
    ranks: u8,
    stalls: u8,
    ids: &[u64],
) -> String {
    format!(
        "[AETHER] cluster retired: region-stalls {ranks} skipped ranks at ({:.2}, {:.2}, {:.2}) — \
         cluster{} {} leave{} GLOBAL ranking, with every cluster minted within \
         {LEDGER_MATCH_M:.1} m of the region (its routes stalled {stalls}x without an arrival; \
         bounded fate; a DONE with retired > 0 is NOT completion evidence)",
        anchor[0],
        anchor[1],
        anchor[2],
        if ids.len() == 1 { "" } else { "s" },
        format_id_list(ids),
        if ids.len() == 1 { "s" } else { "" },
    )
}

pub(super) fn format_id_list(ids: &[u64]) -> String {
    ids.iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn goal_selection_line(
    c: &FrontierCluster,
    goal: [f32; 3],
    choice: Option<&AnchorChoice>,
    grid: &VoxelGrid,
    reach: CorridorReach,
    arrival_radius: f32,
    vis: bool,
) -> Option<String> {
    let d = dist3(goal, c.approach);
    let kind = choice
        .and_then(|ch| ch.kind_of(goal))
        .unwrap_or(if goal == c.approach {
            GoalKind::Approach
        } else if d < arrival_radius {
            GoalKind::Fallback
        } else {
            GoalKind::Viewpoint
        });
    match kind {
        GoalKind::Approach => None,
        GoalKind::Fallback => {
            let marginal = choice.is_some_and(|ch| {
                ch.goal == Some(goal) && ch.r_tier.is_some_and(|(_, g, _)| g == c.approach)
            });
            if vis && !marginal {
                let res = grid.resolution();
                let members = crate::viewpoint::sample_members(&c.cells);
                let cell_of = |p: [f32; 3]| p.map(|v| (v / res).floor() as i32);
                let a_seen =
                    crate::viewpoint::view_score(grid, cell_of(c.approach), &members, reach);
                if 2 * a_seen < members.len() as u32 {
                    let g_seen = crate::viewpoint::view_score(grid, cell_of(goal), &members, reach);
                    return Some(format_blind_approach_fallback_line(
                        c.id,
                        a_seen,
                        g_seen,
                        members.len() as u32,
                        goal,
                        d,
                    ));
                }
            }
            Some(format_approach_fallback_line(c.id, marginal, goal, d))
        }
        GoalKind::Viewpoint => {
            let res = grid.resolution();
            let cell = goal.map(|v| (v / res).floor() as i32);
            let members = crate::viewpoint::sample_members(&c.cells);
            let seen = crate::viewpoint::view_score(grid, cell, &members, reach);
            Some(format_viewpoint_line(
                c.id,
                goal,
                c.centroid,
                d,
                seen,
                members.len() as u32,
                vis,
            ))
        }
    }
}

pub(super) fn format_blind_approach_fallback_line(
    cluster: u64,
    a_seen: u32,
    g_seen: u32,
    sampled: u32,
    goal: [f32; 3],
    from_approach_m: f32,
) -> String {
    format!(
        "[AETHER] GLOBAL: cluster {cluster} approach out of view — it sees {a_seen} of {sampled} \
         sampled members, below half — routing to the shell-clear fallback ({:.2}, {:.2}, {:.2}), \
         {from_approach_m:.2} m from the approach, seeing {g_seen} of {sampled}",
        goal[0], goal[1], goal[2],
    )
}

pub(super) fn format_dwell_pose_line(
    p: [f32; 3],
    goal: [f32; 3],
    banned: bool,
    cluster: u64,
) -> String {
    format!(
        "[AETHER] GLOBAL: dwell holds the pose ({:.2}, {:.2}, {:.2}) — the drone's leg to the goal \
         ({:.2}, {:.2}, {:.2}) {} (cluster {cluster}); facing the cluster from here",
        p[0],
        p[1],
        p[2],
        goal[0],
        goal[1],
        goal[2],
        if banned {
            "is banned or ringed"
        } else {
            "is refused by the pilot's rule"
        },
    )
}

pub(super) fn format_gridpath_line(
    cluster: u64,
    anchor: Option<NodeId>,
    from: Option<[f32; 3]>,
    goal: [f32; 3],
    kind: GoalKind,
    via: &Via,
) -> String {
    let what = match kind {
        GoalKind::Approach => "its approach",
        GoalKind::Fallback => "a shell-clear fallback",
        GoalKind::Viewpoint => "a viewpoint",
    };
    let anchor = match (anchor, from) {
        (Some(a), Some(p)) => format!("node {a} at ({:.2}, {:.2}, {:.2})", p[0], p[1], p[2]),
        _ => "the route's end".to_string(),
    };
    let pts = via
        .points()
        .iter()
        .chain(std::iter::once(&goal))
        .map(|p| format!("({:.2}, {:.2}, {:.2})", p[0], p[1], p[2]))
        .collect::<Vec<_>>()
        .join(" → ");
    format!(
        "[AETHER] GLOBAL: final approach by grid path to cluster {cluster} — no straight hop clears \
         the corridor rule; {what} reached from {anchor} via {pts} ({:.2} m, {} waypoint{}, {})",
        via.metres,
        via.points().len() + 1,
        if via.points().is_empty() { "" } else { "s" },
        if via.margin {
            "R+1 clear"
        } else {
            "clear at the pilot's rule R"
        }
    )
}

pub(super) fn format_via_hold_line(at: [f32; 3], next: [f32; 3], cell: [i32; 3]) -> String {
    format!(
        "[AETHER] GLOBAL: holding final-approach waypoint ({:.2}, {:.2}, {:.2}) — the drone's leg to \
         ({:.2}, {:.2}, {:.2}) is corridor-blocked at cell ({}, {}, {}); it stays the emission until \
         the leg clears",
        at[0], at[1], at[2], next[0], next[1], next[2], cell[0], cell[1], cell[2]
    )
}

pub(super) fn format_via_speed_hold_line(
    at: [f32; 3],
    next: [f32; 3],
    speed: f32,
    why: BrakeWhy,
) -> String {
    let why = match why {
        BrakeWhy::Refused { cell, stop } => format!(
            "its leg is corridor-blocked at cell ({}, {}, {}) from the stop point ({:.2}, {:.2}, \
             {:.2}) ({:.2} m ahead)",
            cell[0], cell[1], cell[2], stop.at[0], stop.at[1], stop.at[2], stop.offset
        ),
        BrakeWhy::Turn | BrakeWhy::Reversal => format!(
            "its bearing is >= {BRAKE_TURN_DEG:.0} deg off the motion above {BRAKE_TURN_MPS:.1} m/s"
        ),
    };
    format!(
        "[AETHER] GLOBAL: holding final-approach waypoint ({:.2}, {:.2}, {:.2}) — the hand-over to \
         ({:.2}, {:.2}, {:.2}) waits for the drone to slow (v={speed:.2} m/s: {why}); the route is \
         kept",
        at[0], at[1], at[2], next[0], next[1], next[2]
    )
}

pub(super) fn format_via_release_line(at: [f32; 3]) -> String {
    format!(
        "[AETHER] GLOBAL: hold on final-approach waypoint ({:.2}, {:.2}, {:.2}) released — popped \
         over a corridor-clear leg to the next waypoint",
        at[0], at[1], at[2]
    )
}

pub(super) fn format_grid_deferred_line(ids: &[u64]) -> String {
    format!(
        "[AETHER] GLOBAL: grid-path budget spent — {} cluster{} deferred ({}): no answer this \
         ranking (neither scored nor counted toward retirement); searched first at the next",
        ids.len(),
        if ids.len() == 1 { "" } else { "s" },
        ids.iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

pub(super) fn format_viewpoint_line(
    cluster: u64,
    goal: [f32; 3],
    centroid: [f32; 3],
    from_approach: f32,
    seen: u32,
    sampled: u32,
    vis: bool,
) -> String {
    let why = if vis {
        "shell-blocked or out of view"
    } else {
        "shell-blocked"
    };
    format!(
        "[AETHER] GLOBAL: cluster {cluster} approach and fallbacks {why} — routing to the \
         viewpoint ({:.2}, {:.2}, {:.2}), {:.2} m from the centroid and {from_approach:.2} m from \
         the approach, seeing {seen} of {sampled} sampled members",
        goal[0],
        goal[1],
        goal[2],
        dist3(goal, centroid),
    )
}

fn format_cause_cell(cell: Option<[i32; 3]>) -> String {
    cell.map_or_else(String::new, |c| {
        format!(" at cell ({}, {}, {})", c[0], c[1], c[2])
    })
}

pub(super) fn format_invalidation_cause(c: &InvalidationCause) -> String {
    match *c {
        InvalidationCause::Blocked { row, cell } => format!(
            "segment blocked{} on {}",
            format_cause_cell(cell),
            row.describe()
        ),
        InvalidationCause::Banned {
            flight,
            on,
            row,
            cell,
        } => {
            let kind = if flight { "ban" } else { "ring" };
            let stops = format!(
                "the validation stops{} on {}",
                format_cause_cell(cell),
                row.describe()
            );
            match (on, row) {
                (BanOn::Goal, RouteBlock::BannedGoal) => format!("{kind} on the goal"),
                (BanOn::Goal, _) => format!("{kind} on the goal ({stops})"),
                (BanOn::Node(n), _) => format!("{kind} on node {n} (not passable: {stops})"),
                (BanOn::Via(k), RouteBlock::BannedVia(_)) => {
                    format!("{kind} on final-approach waypoint {k}")
                }
                (BanOn::Via(k), _) => format!("{kind} on final-approach waypoint {k} ({stops})"),
            }
        }
        InvalidationCause::Unattributed { row } => format!(
            "unattributed (stale as validated; re-walked: clear with the bans ignored, {})",
            match row {
                Some(r) => format!(
                    "no banned tuple named, the validation stops on {}",
                    r.describe()
                ),
                None => "and clear with them live".to_string(),
            }
        ),
        InvalidationCause::Dissolved { cluster: Some(id) } => {
            format!("target cluster {id} dissolved or re-minted")
        }
        InvalidationCause::Dissolved { cluster: None } => {
            "target cluster none (the route had no target)".to_string()
        }
        InvalidationCause::Labelled { cluster } => {
            format!("target cluster {cluster} labelled unobservable residue")
        }
        InvalidationCause::Forced(ForcedKind::Stall) => "forced by a stall".to_string(),
        InvalidationCause::Forced(ForcedKind::Ban) => {
            "forced by a ban at the emission guard".to_string()
        }
        InvalidationCause::Forced(ForcedKind::Ring) => "forced by a ring".to_string(),
        InvalidationCause::Forced(ForcedKind::Brake) => {
            "forced by a brake before a turn".to_string()
        }
    }
}

pub(super) fn format_cause_suffix(causes: &[InvalidationCause]) -> String {
    let cause = if causes.is_empty() {
        "unattributed".to_string()
    } else {
        causes
            .iter()
            .map(format_invalidation_cause)
            .collect::<Vec<_>>()
            .join(" + ")
    };
    format!("; cause: {cause}")
}

/// Text before the cause suffix must not change: log parsers match it.
pub(super) fn format_route_invalidated_line(
    cluster: u64,
    hops: usize,
    approach: [f32; 3],
    causes: &[InvalidationCause],
) -> String {
    format!(
        "[AETHER] GLOBAL: route invalidated — re-routed to cluster {} ({} hops, approach \
         ({:.2}, {:.2}, {:.2})){}",
        cluster,
        hops,
        approach[0],
        approach[1],
        approach[2],
        format_cause_suffix(causes)
    )
}

pub(super) fn format_plan_line(
    mode: Mode,
    pos: [f32; 3],
    chosen: [f32; 4],
    best_gain: u32,
    streak: u32,
    n_candidates: usize,
    committed_age_s: Option<f64>,
) -> String {
    let committed = match committed_age_s {
        Some(age) => format!(" committed={age:.2}"),
        None => " committed=none".to_string(),
    };
    format!(
        "[AETHER] Plan[{:?}]: pos=({:.2}, {:.2}, {:.2}) → target=({:.2}, {:.2}, {:.2}) \
         yaw={:.2} gain={} streak={} (of {} candidates){}",
        mode,
        pos[0],
        pos[1],
        pos[2],
        chosen[0],
        chosen[1],
        chosen[2],
        chosen[3],
        best_gain,
        streak,
        n_candidates,
        committed
    )
}

pub(super) fn format_commit_release_line(
    reason: ReleaseReason,
    c: &Commit,
    now: Timestamp,
    dist: f32,
    abandons: u32,
) -> String {
    let suppressed = if reason.suppresses() {
        format!(" — ring-suppressed {} s", RING_TTL_NS / 1_000_000_000)
    } else {
        String::new()
    };
    let stalled = if reason == ReleaseReason::Stalled {
        format!(
            " (stall abandon {abandons}/{STALL_ABANDON_CAP}); pivot pause {:.2} s (cap {:.1} s{})",
            c.pivot_paused as f64 * 1e-9,
            PIVOT_PAUSE_CAP_NS as f64 * 1e-9,
            if c.pivot_paused > PIVOT_PAUSE_CAP_NS {
                ": lapsed"
            } else {
                ""
            }
        )
    } else {
        String::new()
    };
    format!(
        "[AETHER] LOCAL: commit released ({}) target=({:.2}, {:.2}, {:.2}) after {:.2} s at {:.2} \
         m{}{}",
        reason.label(),
        c.target[0],
        c.target[1],
        c.target[2],
        now.saturating_sub(c.since) as f64 * 1e-9,
        dist,
        suppressed,
        stalled
    )
}

pub(super) fn format_margin_preference_line(
    target: [f32; 3],
    gain: u32,
    best: [f32; 3],
    best_gain: u32,
    cell: [i32; 3],
) -> String {
    format!(
        "[AETHER] LOCAL: R+1 preference — committing to ({:.2}, {:.2}, {:.2}) gain={} over the \
         R-feasible best ({:.2}, {:.2}, {:.2}) gain={} (its leg clears the pilot's rule but not \
         the R+1 margin: cell ({}, {}, {}))",
        target[0],
        target[1],
        target[2],
        gain,
        best[0],
        best[1],
        best[2],
        best_gain,
        cell[0],
        cell[1],
        cell[2]
    )
}

pub(super) fn format_margin_wait_line(
    node: NodeId,
    at: [f32; 3],
    next: [f32; 3],
    cell: [i32; 3],
    bound: Timestamp,
) -> String {
    format!(
        "[AETHER] GLOBAL: margin wait on node {} at ({:.2}, {:.2}, {:.2}) — the drone's leg to \
         the next waypoint ({:.2}, {:.2}, {:.2}) clears the pilot's rule but not the R+1 \
         margin (cell ({}, {}, {})); the node stays the emission (not counted) until that leg \
         clears R+1, at most {:.1} s",
        node,
        at[0],
        at[1],
        at[2],
        next[0],
        next[1],
        next[2],
        cell[0],
        cell[1],
        cell[2],
        bound as f64 * 1e-9
    )
}

pub(super) fn format_approach_fallback_line(
    cluster: u64,
    marginal: bool,
    goal: [f32; 3],
    from_approach_m: f32,
) -> String {
    let why = if marginal {
        "clears only the pilot's rule (R), not the R+1 margin — routing to the R+1-clear fallback"
    } else {
        "unflyable under the corridor rule — routing to the shell-clear fallback"
    };
    format!(
        "[AETHER] GLOBAL: cluster {} approach {} ({:.2}, {:.2}, {:.2}), {:.2} m from the approach",
        cluster, why, goal[0], goal[1], goal[2], from_approach_m
    )
}

pub(super) fn format_route_start_preferred_line(from: NodeId, nearer: NodeId) -> String {
    format!(
        "[AETHER] GLOBAL: route start node {from} preferred over the nearer node {nearer} — the \
         drone's leg to it clears the R+1 margin, to node {nearer} only the pilot's rule (R)"
    )
}

pub(super) fn format_route_start_by_cost_line(entry: &RouteEntry, start: &RouteEntry) -> String {
    let tier = if entry.margin {
        "the R+1 margin"
    } else {
        "only the pilot's rule (R) — no candidate clears the R+1 margin"
    };
    format!(
        "[AETHER] GLOBAL: route start by total cost — node {} at {:.2} m ({:.2} m of flight, \
         turns {:.0} deg) over the ranking's start node {} at {:.2} m ({:.2} m of flight, turns \
         {:.0} deg, {} hops); the drone's leg to it clears {tier}",
        entry.node,
        entry.cost(),
        entry.route_m,
        entry.turns.to_degrees(),
        start.node,
        start.cost(),
        start.route_m,
        start.turns.to_degrees(),
        start.path.len(),
    )
}

pub(super) fn format_margin_wait_lapsed_line(
    node: NodeId,
    w: &MarginWait,
    waited: Timestamp,
    next: [f32; 3],
) -> String {
    format!(
        "[AETHER] GLOBAL: margin wait on node {} lapsed after {} cycles ({:.2} s{}) — popped \
         over a leg clear at the pilot's rule (R) only to the next waypoint ({:.2}, {:.2}, {:.2})",
        node,
        w.cycles,
        waited as f64 * 1e-9,
        if w.lapsed {
            "; S3-6's no-progress window: the drone stopped closing on the node"
        } else {
            ""
        },
        next[0],
        next[1],
        next[2]
    )
}

pub(super) fn format_margin_wait_ended_line(
    node: NodeId,
    w: &MarginWait,
    waited: Timestamp,
) -> String {
    format!(
        "[AETHER] GLOBAL: margin wait on node {} ended after {} cycles ({:.2} s) — popped over a \
         leg clear at the R+1 margin",
        node,
        w.cycles,
        waited as f64 * 1e-9
    )
}

pub(super) fn format_hold_into_wait_line(
    node: NodeId,
    cycles: u32,
    resumed: Option<Timestamp>,
) -> String {
    let tail = match resumed {
        Some(used) => format!(
            "the margin wait for R+1 resumes ({:.2} s of {:.1} s used)",
            used as f64 * 1e-9,
            MARGIN_WAIT_NS as f64 * 1e-9
        ),
        None => "a margin wait for R+1 follows".to_string(),
    };
    format!(
        "[AETHER] GLOBAL: hold on node {node} released after {cycles} cycles — the leg to the next \
         waypoint clears the pilot's rule; {tail}"
    )
}

pub(super) fn format_hold_line(
    node: NodeId,
    at: [f32; 3],
    next: [f32; 3],
    cell: [i32; 3],
    wait: Option<(MarginWait, Timestamp)>,
) -> String {
    let kept = match wait {
        Some((w, _)) if w.lapsed => "; the margin wait on this node already lapsed (S3-6's \
                                     no-progress window) — the hold's next stall is S3-6's"
            .to_string(),
        Some((w, now)) => format!(
            "; the margin wait on this node keeps its clock ({:.2} s of {:.1} s used)",
            now.saturating_sub(w.since) as f64 * 1e-9,
            MARGIN_WAIT_NS as f64 * 1e-9
        ),
        None => String::new(),
    };
    format!(
        "[AETHER] GLOBAL: holding node {} at ({:.2}, {:.2}, {:.2}) — the drone's leg to the next \
         waypoint ({:.2}, {:.2}, {:.2}) is corridor-blocked at cell ({}, {}, {}); the node stays \
         the emission (not counted) until that leg clears{}",
        node, at[0], at[1], at[2], next[0], next[1], next[2], cell[0], cell[1], cell[2], kept
    )
}

pub(super) fn format_uncommitted_release_line(
    u: &UncommittedEmission,
    now: Timestamp,
    dist: f32,
) -> String {
    format!(
        "[AETHER] LOCAL: uncommitted emission released ({}) target=({:.2}, {:.2}, {:.2}) after \
         {:.2} s at {:.2} m — ring-suppressed {} s",
        ReleaseReason::Refused.label(),
        u.target[0],
        u.target[1],
        u.target[2],
        now.saturating_sub(u.since) as f64 * 1e-9,
        dist,
        RING_TTL_NS / 1_000_000_000
    )
}

pub(super) fn format_gain_exit_line(
    best_gain: u32,
    threshold: u32,
    ep: GlobalEpisode,
    k_exit: u32,
    displacement: f32,
    min_displacement: f32,
    cluster: Option<u64>,
) -> String {
    let a = ep.armed_at;
    format!(
        "[AETHER] GLOBAL → LOCAL: gain recovered — best feasible gain {} ≥ {} on {} \
         consecutive GLOBAL cycles (≥ {}), {:.2} m from where this GLOBAL episode armed at \
         ({:.2}, {:.2}, {:.2}) (≥ {:.2} m); route to cluster {} dropped, no visit recorded",
        best_gain,
        threshold,
        ep.gain_cycles,
        k_exit,
        displacement,
        a[0],
        a[1],
        a[2],
        min_displacement,
        cluster.map_or_else(|| "none".to_string(), |id| id.to_string())
    )
}

pub(super) fn format_flown_sever_line(a: NodeId, b: NodeId, out_of_view: bool) -> String {
    format!(
        "[AETHER] graph edge severed: {}-{} (flown edge: evidenced OCCUPIED on {} consecutive \
         grids){}",
        a,
        b,
        crate::graph::EDGE_SEVER_GRIDS,
        if out_of_view {
            " — out of view: blocked only through world memory beyond the window"
        } else {
            ""
        }
    )
}

pub(super) fn format_chain_line(
    chain: &crate::graph::ChainBridge,
    graph: &TopologicalGraph,
) -> String {
    let at = |id: NodeId| {
        graph.position(id).map_or_else(
            || "(?)".to_string(),
            |p| format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z),
        )
    };
    let head = |gap: &crate::graph::ChainGap, kind: &str| {
        format!(
            "[AETHER] graph chain {kind}: node {} at {} was minted out of sight of the flown \
             path's attachment node {} at {}",
            gap.node,
            at(gap.node),
            gap.attached,
            at(gap.attached)
        )
    };
    match chain {
        crate::graph::ChainBridge::Bridged {
            gap,
            nodes,
            margin,
            metres,
        } => format!(
            "{} — joined to it through {} planner-placed node{} {} ({metres:.2} m, {})",
            head(gap, "bridged"),
            nodes.len(),
            if nodes.len() == 1 { "" } else { "s" },
            nodes
                .iter()
                .map(|&w| format!("{w} at {}", at(w)))
                .collect::<Vec<_>>()
                .join(" → "),
            if *margin {
                "legs clear R+1"
            } else {
                "legs clear R only"
            }
        ),
        crate::graph::ChainBridge::Broken { gap } => format!(
            "{} — no bridge on this grid (observed FREE, corridor-clear, in band, within {:.0} m, \
             at most {} legs, each clear both ways through observed FREE): the flown chain is \
             split here",
            head(gap, "broken"),
            crate::gridpath::GRIDPATH_REACH_M,
            crate::gridpath::GRIDPATH_MAX_WAYPOINTS
        ),
    }
}

pub(super) fn format_sever_bridge_line(
    s: &crate::graph::SeverBridge,
    graph: &TopologicalGraph,
) -> String {
    let Some((nodes, via)) = &s.bridge else {
        return format!(
            "[AETHER] graph edge unbridged: {}-{} (severed flown edge) — no bridge on this grid \
             (observed FREE, corridor-clear, in band, within {:.0} m, at most {} legs, each clear \
             both ways through observed FREE): the graph splits here unless another path joins \
             its ends",
            s.a,
            s.b,
            crate::gridpath::GRIDPATH_REACH_M,
            crate::gridpath::GRIDPATH_MAX_WAYPOINTS
        );
    };
    let at = |id: NodeId| {
        graph.position(id).map_or_else(
            || "(?)".to_string(),
            |p| format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z),
        )
    };
    format!(
        "[AETHER] graph edge bridged: {}-{} (severed flown edge) — joined through {} \
         planner-placed node{} {} ({:.2} m, {})",
        s.a,
        s.b,
        nodes.len(),
        if nodes.len() == 1 { "" } else { "s" },
        nodes
            .iter()
            .map(|&w| format!("{w} at {}", at(w)))
            .collect::<Vec<_>>()
            .join(" → "),
        via.metres,
        if via.margin {
            "legs clear R+1"
        } else {
            "legs clear R only"
        }
    )
}

pub(super) fn format_split_join_line(
    j: &crate::graph::SplitJoin,
    graph: &TopologicalGraph,
    at: &str,
) -> String {
    let pos = |id: NodeId| {
        graph.position(id).map_or_else(
            || "(?)".to_string(),
            |p| format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z),
        )
    };
    format!(
        "[AETHER] graph split joined: node {} at {} to node {} at {} through {} planner-placed \
         node{}{} ({:.2} m, {}) — at {at}",
        j.a,
        pos(j.a),
        j.m,
        pos(j.m),
        j.nodes.len(),
        if j.nodes.len() == 1 { "" } else { "s" },
        j.nodes
            .iter()
            .map(|&w| format!(" {w} at {}", pos(w)))
            .collect::<Vec<_>>()
            .join(" →"),
        j.via.metres,
        if j.via.margin {
            "legs clear R+1"
        } else {
            "legs clear R only"
        }
    )
}

pub(super) fn format_unobs_witness(pose: GVox, f: GVox, u: GVox, res: f32) -> String {
    let p = pose.map(|v| (v as f32 + 0.5) * res);
    format!(
        "a pose at ({:.2}, {:.2}, {:.2}) images its UNKNOWN face ({}, {}, {})->({}, {}, {})",
        p[0], p[1], p[2], f[0], f[1], f[2], u[0], u[1], u[2]
    )
}

fn format_unobs_front(f: GVox, u: GVox, front: bool) -> String {
    if !front {
        return String::new();
    }
    let w = front_voxel(f, u);
    format!(
        " through its OCCUPIED front voxel ({}, {}, {})",
        w[0], w[1], w[2]
    )
}

pub(super) fn format_unobs_trail_line(id: u64, v: TrailVerdict, res: f32) -> String {
    match v {
        TrailVerdict::Observable { pose, f, u, front } => format!(
            "[AETHER] UNOBS: cluster {id} observable — {}{} — stays a cluster",
            format_unobs_witness(pose, f, u, res),
            format_unobs_front(f, u, front)
        ),
        TrailVerdict::Doubt(why) => format!(
            "[AETHER] UNOBS: cluster {id} in doubt — {} — stays a cluster (U3: any doubt keeps it one)",
            why.as_str()
        ),
        TrailVerdict::Deferred => format!(
            "[AETHER] UNOBS: cluster {id} deferred — its first proof is in progress, sliced over \
             planning cycles — stays a cluster, unjudged: never ranked until its verdict lands"
        ),
        TrailVerdict::Residue => format!("[AETHER] UNOBS: cluster {id} is unobservable residue"),
    }
}

pub(super) fn format_unobs_done_deferred_line(reproofs: &[u64], firsts: &[u64]) -> String {
    let ids = |v: &[u64]| {
        v.iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut parts = Vec::new();
    if !reproofs.is_empty() {
        parts.push(format!(
            "the re-proof of residue cluster(s) {} (held)",
            ids(reproofs)
        ));
    }
    if !firsts.is_empty() {
        parts.push(format!(
            "the first proof of cluster(s) {} (live)",
            ids(firsts)
        ));
    }
    format!(
        "[AETHER] UNOBS: DONE deferred — {} in progress — the DONE entry waits for their verdicts",
        parts.join("; ")
    )
}

pub(super) fn format_unobs_done_deferral_end_line(
    cycles: u32,
    span: Timestamp,
    forced: &[u64],
    entered: bool,
) -> String {
    let forced = if forced.is_empty() {
        "none".to_string()
    } else {
        forced
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "[AETHER] UNOBS: DONE deferral over after {cycles} cycle(s), {:.2} s — re-proofs forced: \
         {forced} — {}",
        span as f64 * 1e-9,
        if entered {
            "DONE entered"
        } else {
            "the entry left (a ranking read a live unretired cluster, or none ran)"
        }
    )
}

pub(super) fn format_unobs_done_retired_line(
    retired: &[(u64, Option<TrailVerdict>)],
    res: f32,
) -> String {
    let ids: Vec<String> = retired.iter().map(|r| r.0.to_string()).collect();
    let last: Vec<String> = retired
        .iter()
        .map(|&(id, v)| {
            let what = match v {
                Some(TrailVerdict::Observable { pose, f, u, front }) => format!(
                    "observable ({}{})",
                    format_unobs_witness(pose, f, u, res),
                    format_unobs_front(f, u, front)
                ),
                Some(TrailVerdict::Doubt(why)) => format!("in doubt ({})", why.as_str()),
                Some(TrailVerdict::Deferred) => "deferred".to_string(),
                Some(TrailVerdict::Residue) => "residue".to_string(),
                None => "unjudged".to_string(),
            };
            format!("{id} {what}")
        })
        .collect();
    format!(
        "[AETHER] UNOBS: DONE leaves {} retired cluster(s), ids {} — the last verdict of each: {} — \
         each one's trail is its UNOBS lines",
        retired.len(),
        ids.join(", "),
        last.join("; ")
    )
}

pub(super) fn format_skin_v_clause(p: &ResidueProof) -> String {
    match p.bar {
        Some(b) => format!(
            "{SKIN_V_LABEL_TEXT} — best {} of {} sampled members seen, {} poses pass",
            b.best, b.sampled, b.passing
        ),
        None => String::new(),
    }
}

pub(super) fn format_skin_v_claim(p: &ResidueProof) -> String {
    match p.bar {
        Some(b) => format!(
            " that passes the VIS bar (>= {} of {} sampled members seen)",
            crate::viewpoint::bar_need(b.sampled as usize),
            b.sampled
        ),
        None => String::new(),
    }
}

pub(super) fn format_residue_label_line(
    c: &FrontierCluster,
    p: &ResidueProof,
    inherited: Option<u64>,
) -> String {
    let (lo, hi) = c.aabb;
    let (how, claim) = match inherited {
        Some(from) => (
            format!(
                " (inherited from residue cluster {from}: its cells and faces a subset, its search \
                 box no weaker)"
            ),
            String::new(),
        ),
        None => (
            format!(
                " ({} poses, {} rays{})",
                p.poses,
                p.rays,
                format_skin_v_clause(p)
            ),
            format_skin_v_claim(p),
        ),
    };
    format!(
        "[AETHER] UNOBS: cluster {} is unobservable residue — {} cells, centroid ({:.2}, {:.2}, \
         {:.2}), box ({:.2}, {:.2}, {:.2})..({:.2}, {:.2}, {:.2}): no flyable pose (in band, \
         shell-clear, reachable){} within {:.1} m images any of its {} UNKNOWN faces at >= {:.0} \
         deg{} — removed from the live set: never retired, never routed to",
        c.id,
        c.cells.len(),
        c.centroid[0],
        c.centroid[1],
        c.centroid[2],
        lo[0],
        lo[1],
        lo[2],
        hi[0],
        hi[1],
        hi[2],
        claim,
        p.range_m,
        p.targets.len(),
        crate::residue::MIN_INCIDENCE_DEG,
        how
    )
}

/// Logged when a re-proof keeps a label under a different rule than its stored proof.
pub(super) fn format_residue_hold_line(id: u64, p: &ResidueProof) -> String {
    let (rule, why) = match p.bar {
        Some(_) => ("U3-V", "an unseen dwell marked its region"),
        None => (
            "U3's letter",
            "its region no longer marked by an unseen dwell",
        ),
    };
    format!(
        "[AETHER] UNOBS: residue cluster {id} held under {rule} — {why}: its re-proof found no \
         flyable pose (in band, shell-clear, reachable){} within {:.1} m imaging any of its {} \
         UNKNOWN faces at >= {:.0} deg ({} poses, {} rays{}) — stays residue",
        format_skin_v_claim(p),
        p.range_m,
        p.targets.len(),
        crate::residue::MIN_INCIDENCE_DEG,
        p.poses,
        p.rays,
        format_skin_v_clause(p)
    )
}

pub(super) fn format_residue_release_line(id: u64, why: &LiveVerdict, res: f32) -> String {
    let reason = match why {
        LiveVerdict::Observable(w) => {
            let p = w.pose.map(|v| (v as f32 + 0.5) * res);
            format!(
                "a pose at ({:.2}, {:.2}, {:.2}) images its UNKNOWN face ({}, {}, {})->({}, {}, {})",
                p[0], p[1], p[2], w.target.f[0], w.target.f[1], w.target.f[2], w.target.u[0],
                w.target.u[1], w.target.u[2]
            )
        }
        LiveVerdict::Doubt { why, .. } => format!("no longer provable ({})", why.as_str()),
    };
    format!(
        "[AETHER] UNOBS: residue cluster {id} released — its search box changed: {reason} — back in \
         the live set"
    )
}

pub(super) fn format_residue_dissolved_line(id: u64, cells: usize) -> String {
    format!(
        "[AETHER] UNOBS: residue cluster {id} dissolved — one of its {cells} cells changed state \
         under observation; its successors are judged afresh"
    )
}

pub(super) fn format_residue_done_line(clusters: &[FrontierCluster]) -> String {
    let cells: usize = clusters.iter().map(|c| c.cells.len()).sum();
    let ids: Vec<String> = clusters.iter().map(|c| c.id.to_string()).collect();
    format!(
        "[AETHER] UNOBS: DONE with {} unobservable residue cluster(s), {} cells (ids {}) — reported, \
         not clusters (U3): never retired, not completion counter-evidence",
        clusters.len(),
        cells,
        ids.join(", ")
    )
}
