use super::*;

/// Sent every cycle so peers refresh one pheromone cell; a failed publish is non-fatal.
pub(super) fn publish_own_intent(
    swarm: Option<&SwarmState>,
    drone_id: DroneId,
    chosen: [f32; 4],
    timestamp_nanos: Timestamp,
) {
    let Some(swarm) = swarm else {
        return;
    };
    let intent = IntentMessage {
        drone_id,
        x: chosen[0],
        y: chosen[1],
        z: chosen[2],
        timestamp: timestamp_nanos,
    };
    if let Err(e) = swarm.publish(&intent) {
        eprintln!("[AETHER] WARN: intent publish failed: {}", e);
    }
}

/// Returns `None` for non-finite input: the cast would saturate and store garbage.
pub(super) fn world_to_pheromone_cell(world: [f32; 3], resolution: f32) -> Option<(i32, i32, i32)> {
    if !world[0].is_finite() || !world[1].is_finite() || !world[2].is_finite() {
        return None;
    }
    Some((
        (world[0] / resolution).floor() as i32,
        (world[1] / resolution).floor() as i32,
        (world[2] / resolution).floor() as i32,
    ))
}

pub(super) fn ingest_intents(
    intents: &[IntentMessage],
    resolution: f32,
    pheromones: &mut PheromoneMap,
    now: Timestamp,
) {
    for msg in intents {
        if let Some(cell) = world_to_pheromone_cell([msg.x, msg.y, msg.z], resolution) {
            pheromones.merge(cell, PheromoneEntry::new(msg.timestamp, msg.drone_id));
        }
    }
    pheromones.sweep_expired(now);
}

pub(super) fn compute_effective_gain(
    raw_gain: u32,
    cand_world: [f32; 3],
    pheromones: &PheromoneMap,
    self_drone_id: DroneId,
    swarm_penalty: f32,
    resolution: f32,
) -> f32 {
    let raw = raw_gain as f32;
    let Some(cell) = world_to_pheromone_cell(cand_world, resolution) else {
        return raw;
    };
    let Some(entry) = pheromones.get(cell) else {
        return raw;
    };
    if entry.drone_id == self_drone_id {
        return raw;
    }
    raw * (1.0 - swarm_penalty)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select_first_feasible_candidate(
    candidates: &[[f32; 3]],
    raw_gains: &[u32],
    pheromones: &PheromoneMap,
    self_drone_id: DroneId,
    swarm_penalty: f32,
    resolution: f32,
    grid: &VoxelGrid,
    drone_pos: [f32; 3],
    policy: CorridorPolicy,
) -> Option<(usize, u32)> {
    if candidates.is_empty() || raw_gains.len() != candidates.len() {
        return None;
    }
    let effective: Vec<f32> = (0..candidates.len())
        .map(|i| {
            compute_effective_gain(
                raw_gains[i],
                candidates[i],
                pheromones,
                self_drone_id,
                swarm_penalty,
                resolution,
            )
        })
        .collect();
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| effective[b].total_cmp(&effective[a]).then(a.cmp(&b)));
    for &i in &order {
        // The pilot's corridor rule, so a candidate the pilot would refuse is never selected.
        if grid.corridor_clear(drone_pos, candidates[i], policy) {
            return Some((i, raw_gains[i]));
        }
    }
    None
}

pub(super) fn maybe_publish_new_graph_node(
    swarm: Option<&SwarmState>,
    drone_id: DroneId,
    new_node_id: Option<NodeId>,
    world_pos: [f32; 3],
    timestamp_nanos: Timestamp,
) {
    let (Some(node_id), Some(swarm)) = (new_node_id, swarm) else {
        return;
    };
    let msg = GraphNodeMessage {
        drone_id,
        peer_node_id: node_id,
        x: world_pos[0],
        y: world_pos[1],
        z: world_pos[2],
        timestamp: timestamp_nanos,
    };
    if let Err(e) = swarm.publish_graph_node(&msg) {
        eprintln!("[AETHER] WARN: graph-node publish failed: {}", e);
    }
}
