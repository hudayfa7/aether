// SPDX-License-Identifier: Apache-2.0
// Swarm coordination: last-writer-wins pheromone map, peer graph-node store,
// versioned little-endian wire messages and the Zenoh pub/sub state.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

pub type CellId = (i32, i32, i32);

pub type DroneId = u32;

/// Nanoseconds from the planner's clock: ROS time under use_sim_time, else wall clock.
pub type Timestamp = u64;

/// Field order matters: the derived Ord compares timestamp, then drone_id as tie-break.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PheromoneEntry {
    pub timestamp: Timestamp,
    pub drone_id: DroneId,
}

impl PheromoneEntry {
    pub fn new(timestamp: Timestamp, drone_id: DroneId) -> Self {
        Self {
            timestamp,
            drone_id,
        }
    }
}

pub struct PheromoneMap {
    entries: HashMap<CellId, PheromoneEntry>,
    decay_nanos: u64,
}

impl PheromoneMap {
    pub fn new(decay_nanos: u64) -> Self {
        Self {
            entries: HashMap::new(),
            decay_nanos,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, cell: CellId) -> Option<&PheromoneEntry> {
        self.entries.get(&cell)
    }

    pub fn merge(&mut self, cell: CellId, incoming: PheromoneEntry) -> bool {
        match self.entries.get(&cell) {
            Some(existing) if *existing >= incoming => false,
            _ => {
                self.entries.insert(cell, incoming);
                true
            }
        }
    }

    pub fn sweep_expired(&mut self, now: Timestamp) -> usize {
        let decay = self.decay_nanos;
        let before = self.entries.len();
        self.entries
            .retain(|_, entry| entry.timestamp.saturating_add(decay) > now);
        before - self.entries.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeerGraphRecord {
    pub position: [f32; 3],
    pub timestamp: Timestamp,
}

/// Peer graph nodes keyed by (drone_id, node id), for coverage only; never decays.
#[derive(Debug, Default)]
pub struct PeerGraphNodes {
    entries: HashMap<(DroneId, u32), PeerGraphRecord>,
}

impl PeerGraphNodes {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn merge(&mut self, msg: &GraphNodeMessage) -> bool {
        let key = (msg.drone_id, msg.peer_node_id);
        if self.entries.contains_key(&key) {
            return false;
        }
        self.entries.insert(
            key,
            PeerGraphRecord {
                position: [msg.x, msg.y, msg.z],
                timestamp: msg.timestamp,
            },
        );
        true
    }

    #[cfg(test)]
    pub fn get(&self, key: (DroneId, u32)) -> Option<&PeerGraphRecord> {
        self.entries.get(&key)
    }
}

/// Version tag at byte 0 of every swarm payload; decoders drop any other tag. Never 0.
/// pub(crate) so cbindgen keeps it out of the C header.
pub(crate) const WIRE_VERSION: u8 = 1;

const WIRE_HEADER_LEN: usize = 1;

/// Must never panic: callers run on Zenoh callback threads over untrusted network bytes.
fn versioned_body(bytes: &[u8], wire_len: usize) -> Option<&[u8]> {
    if bytes.len() != wire_len {
        return None;
    }
    let (&tag, body) = bytes.split_first()?;
    if tag != WIRE_VERSION {
        return None;
    }
    Some(body)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntentMessage {
    pub drone_id: DroneId,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub timestamp: Timestamp,
}

pub const INTENT_WIRE_LEN: usize = WIRE_HEADER_LEN + 24;

impl IntentMessage {
    pub fn encode(&self) -> [u8; INTENT_WIRE_LEN] {
        const H: usize = WIRE_HEADER_LEN;
        let mut buf = [0u8; INTENT_WIRE_LEN];
        buf[0] = WIRE_VERSION;
        buf[H..H + 4].copy_from_slice(&self.drone_id.to_le_bytes());
        buf[H + 4..H + 8].copy_from_slice(&self.x.to_le_bytes());
        buf[H + 8..H + 12].copy_from_slice(&self.y.to_le_bytes());
        buf[H + 12..H + 16].copy_from_slice(&self.z.to_le_bytes());
        buf[H + 16..H + 24].copy_from_slice(&self.timestamp.to_le_bytes());
        buf
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let body = versioned_body(bytes, INTENT_WIRE_LEN)?;
        Some(Self {
            drone_id: u32::from_le_bytes(body[0..4].try_into().ok()?),
            x: f32::from_le_bytes(body[4..8].try_into().ok()?),
            y: f32::from_le_bytes(body[8..12].try_into().ok()?),
            z: f32::from_le_bytes(body[12..16].try_into().ok()?),
            timestamp: u64::from_le_bytes(body[16..24].try_into().ok()?),
        })
    }
}

pub type IntentInbox = Arc<Mutex<VecDeque<IntentMessage>>>;

/// Must stay flat and shared by all drones; a per-drone key would stop coordination.
pub const INTENT_KEY_EXPR: &str = "swarm/intentions";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphNodeMessage {
    pub drone_id: DroneId,
    pub peer_node_id: u32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub timestamp: Timestamp,
}

pub const GRAPH_NODE_WIRE_LEN: usize = WIRE_HEADER_LEN + 28;

impl GraphNodeMessage {
    pub fn encode(&self) -> [u8; GRAPH_NODE_WIRE_LEN] {
        const H: usize = WIRE_HEADER_LEN;
        let mut buf = [0u8; GRAPH_NODE_WIRE_LEN];
        buf[0] = WIRE_VERSION;
        buf[H..H + 4].copy_from_slice(&self.drone_id.to_le_bytes());
        buf[H + 4..H + 8].copy_from_slice(&self.peer_node_id.to_le_bytes());
        buf[H + 8..H + 12].copy_from_slice(&self.x.to_le_bytes());
        buf[H + 12..H + 16].copy_from_slice(&self.y.to_le_bytes());
        buf[H + 16..H + 20].copy_from_slice(&self.z.to_le_bytes());
        buf[H + 20..H + 28].copy_from_slice(&self.timestamp.to_le_bytes());
        buf
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let body = versioned_body(bytes, GRAPH_NODE_WIRE_LEN)?;
        Some(Self {
            drone_id: u32::from_le_bytes(body[0..4].try_into().ok()?),
            peer_node_id: u32::from_le_bytes(body[4..8].try_into().ok()?),
            x: f32::from_le_bytes(body[8..12].try_into().ok()?),
            y: f32::from_le_bytes(body[12..16].try_into().ok()?),
            z: f32::from_le_bytes(body[16..20].try_into().ok()?),
            timestamp: u64::from_le_bytes(body[20..28].try_into().ok()?),
        })
    }
}

pub type GraphNodeInbox = Arc<Mutex<VecDeque<GraphNodeMessage>>>;

pub const GRAPH_KEY_EXPR: &str = "swarm/graph_nodes";

pub fn filter_incoming_graph(payload: &[u8], self_drone_id: DroneId) -> Option<GraphNodeMessage> {
    let msg = GraphNodeMessage::decode(payload)?;
    if msg.drone_id == self_drone_id {
        return None;
    }
    Some(msg)
}

pub struct SwarmState {
    _session: Option<zenoh::Session>,
    intent_publisher: Option<zenoh::pubsub::Publisher<'static>>,
    _intent_subscriber: Option<zenoh::pubsub::Subscriber<()>>,
    intent_inbox: IntentInbox,
    graph_publisher: Option<zenoh::pubsub::Publisher<'static>>,
    _graph_subscriber: Option<zenoh::pubsub::Subscriber<()>>,
    graph_inbox: GraphNodeInbox,
    #[cfg(test)]
    published_graph_log: Arc<Mutex<Vec<GraphNodeMessage>>>,
    #[cfg(test)]
    published_intent_log: Arc<Mutex<Vec<IntentMessage>>>,
}

/// Drops bad payloads and our own looped-back intents, which would push us off our target.
pub fn filter_incoming(payload: &[u8], self_drone_id: DroneId) -> Option<IntentMessage> {
    let msg = IntentMessage::decode(payload)?;
    if msg.drone_id == self_drone_id {
        return None;
    }
    Some(msg)
}

impl SwarmState {
    pub fn new(drone_id: DroneId) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::new_with_config(drone_id, zenoh::Config::default())
    }

    fn new_with_config(
        drone_id: DroneId,
        config: zenoh::Config,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        use zenoh::Wait;

        let session = zenoh::open(config).wait()?;

        let intent_publisher = session.declare_publisher(INTENT_KEY_EXPR).wait()?;
        let intent_inbox: IntentInbox = Arc::new(Mutex::new(VecDeque::new()));
        let intent_cb = intent_inbox.clone();
        let self_id = drone_id;
        let intent_subscriber = session
            .declare_subscriber(INTENT_KEY_EXPR)
            .callback(move |sample| {
                let bytes = sample.payload().to_bytes();
                let Some(msg) = filter_incoming(&bytes, self_id) else {
                    return;
                };
                if let Ok(mut queue) = intent_cb.lock() {
                    queue.push_back(msg);
                }
            })
            .wait()?;

        let graph_publisher = session.declare_publisher(GRAPH_KEY_EXPR).wait()?;
        let graph_inbox: GraphNodeInbox = Arc::new(Mutex::new(VecDeque::new()));
        let graph_cb = graph_inbox.clone();
        let graph_subscriber = session
            .declare_subscriber(GRAPH_KEY_EXPR)
            .callback(move |sample| {
                let bytes = sample.payload().to_bytes();
                let Some(msg) = filter_incoming_graph(&bytes, self_id) else {
                    return;
                };
                if let Ok(mut queue) = graph_cb.lock() {
                    queue.push_back(msg);
                }
            })
            .wait()?;

        Ok(Self {
            _session: Some(session),
            intent_publisher: Some(intent_publisher),
            _intent_subscriber: Some(intent_subscriber),
            intent_inbox,
            graph_publisher: Some(graph_publisher),
            _graph_subscriber: Some(graph_subscriber),
            graph_inbox,
            #[cfg(test)]
            published_graph_log: Arc::new(Mutex::new(Vec::new())),
            #[cfg(test)]
            published_intent_log: Arc::new(Mutex::new(Vec::new())),
        })
    }

    #[cfg(test)]
    pub fn new_isolated_for_test(
        drone_id: DroneId,
        net: &IsolatedTestNet,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::new_with_config(drone_id, net.config())
    }

    #[cfg(test)]
    pub fn new_for_test(_drone_id: DroneId) -> Self {
        Self {
            _session: None,
            intent_publisher: None,
            _intent_subscriber: None,
            intent_inbox: Arc::new(Mutex::new(VecDeque::new())),
            graph_publisher: None,
            _graph_subscriber: None,
            graph_inbox: Arc::new(Mutex::new(VecDeque::new())),
            published_graph_log: Arc::new(Mutex::new(Vec::new())),
            published_intent_log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn publish(
        &self,
        msg: &IntentMessage,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        use zenoh::Wait;
        #[cfg(test)]
        {
            if let Ok(mut log) = self.published_intent_log.lock() {
                log.push(*msg);
            }
        }
        if let Some(pubr) = &self.intent_publisher {
            let bytes = msg.encode();
            pubr.put(bytes.to_vec()).wait()?;
        }
        Ok(())
    }

    pub fn publish_graph_node(
        &self,
        msg: &GraphNodeMessage,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        use zenoh::Wait;
        #[cfg(test)]
        {
            if let Ok(mut log) = self.published_graph_log.lock() {
                log.push(*msg);
            }
        }
        if let Some(pubr) = &self.graph_publisher {
            let bytes = msg.encode();
            pubr.put(bytes.to_vec()).wait()?;
        }
        Ok(())
    }

    pub fn drain(&self) -> Vec<IntentMessage> {
        match self.intent_inbox.lock() {
            Ok(mut queue) => queue.drain(..).collect(),
            Err(_) => Vec::new(),
        }
    }

    pub fn drain_graph_nodes(&self) -> Vec<GraphNodeMessage> {
        match self.graph_inbox.lock() {
            Ok(mut queue) => queue.drain(..).collect(),
            Err(_) => Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn inject_graph_node_for_test(&self, msg: GraphNodeMessage) {
        if let Ok(mut queue) = self.graph_inbox.lock() {
            queue.push_back(msg);
        }
    }

    #[cfg(test)]
    pub fn published_graph_nodes_for_test(&self) -> Vec<GraphNodeMessage> {
        self.published_graph_log
            .lock()
            .map(|log| log.clone())
            .unwrap_or_default()
    }

    #[cfg(test)]
    pub fn published_intents_for_test(&self) -> Vec<IntentMessage> {
        self.published_intent_log
            .lock()
            .map(|log| log.clone())
            .unwrap_or_default()
    }
}

#[cfg(test)]
const ISOLATED_PORT_BASE: u32 = 20_000;
#[cfg(test)]
const ISOLATED_PID_SLOTS: u32 = 199;
#[cfg(test)]
const ISOLATED_MAX_CLAIMS: u32 = 64;
#[cfg(test)]
const ISOLATED_GROUP_OCTET_BASE: u32 = 225;
#[cfg(test)]
const ISOLATED_GROUP_OCTET_SPAN: u32 = 26;

#[cfg(test)]
const _: () = {
    // Stay below Linux's default ephemeral port floor (32768).
    assert!(
        ISOLATED_PORT_BASE
            + (ISOLATED_PID_SLOTS - 1) * ISOLATED_MAX_CLAIMS
            + (ISOLATED_MAX_CLAIMS - 1)
            < 32_768
    );
    assert!(ISOLATED_PORT_BASE > 7_447);
    // Avoid the Zenoh default group (224.0.0.224) and mDNS (224.0.0.251).
    assert!(ISOLATED_GROUP_OCTET_BASE >= 225);
    assert!(ISOLATED_GROUP_OCTET_BASE + ISOLATED_GROUP_OCTET_SPAN - 1 <= 250);
};

/// Test-only isolated Zenoh net: each test claims one unique multicast scouting port.
/// The port, not the group, isolates: Linux can deliver other groups on a shared port.
#[cfg(test)]
#[derive(Clone)]
pub struct IsolatedTestNet {
    sockaddr: String,
}

#[cfg(test)]
impl IsolatedTestNet {
    pub fn claim() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT_CLAIM: AtomicUsize = AtomicUsize::new(0);
        let claim_index = NEXT_CLAIM.fetch_add(1, Ordering::Relaxed) as u32;
        assert!(
            claim_index < ISOLATED_MAX_CLAIMS,
            "IsolatedTestNet claim cap exceeded ({claim_index} >= {ISOLATED_MAX_CLAIMS}); \
             widening ISOLATED_MAX_CLAIMS requires re-proving the const-asserted port bounds"
        );
        let pid_window = std::process::id() % ISOLATED_PID_SLOTS;
        let port = ISOLATED_PORT_BASE + pid_window * ISOLATED_MAX_CLAIMS + claim_index;
        let group_octet = ISOLATED_GROUP_OCTET_BASE + claim_index % ISOLATED_GROUP_OCTET_SPAN;
        let sockaddr = format!("224.0.0.{group_octet}:{port}");
        eprintln!("[IsolatedTestNet] claim {claim_index} -> {sockaddr} (pid window {pid_window})");
        Self { sockaddr }
    }

    pub fn config(&self) -> zenoh::Config {
        let mut config = zenoh::Config::default();
        // The JSON5 value must be a quoted string.
        config
            .insert_json5(
                "scouting/multicast/address",
                &format!("\"{}\"", self.sockaddr),
            )
            .expect("claimed multicast sockaddr must be valid JSON5");
        config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DECAY_30S_NS: u64 = 30_000_000_000;

    #[test]
    fn test_empty_map_has_no_entries() {
        let map = PheromoneMap::new(DECAY_30S_NS);
        assert_eq!(map.len(), 0);
        assert!(map.is_empty());
        assert_eq!(map.get((0, 0, 0)), None);
    }

    #[test]
    fn test_insert_claims_cell() {
        let mut map = PheromoneMap::new(DECAY_30S_NS);
        let updated = map.merge((3, 4, 5), PheromoneEntry::new(100, 1));
        assert!(updated);
        let got = map.get((3, 4, 5)).expect("entry present");
        assert_eq!(got.drone_id, 1);
        assert_eq!(got.timestamp, 100);
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn test_lww_newer_timestamp_wins() {
        let mut map = PheromoneMap::new(DECAY_30S_NS);
        map.merge((0, 0, 0), PheromoneEntry::new(100, 1));
        let updated = map.merge((0, 0, 0), PheromoneEntry::new(200, 2));
        assert!(updated);
        let got = map.get((0, 0, 0)).expect("entry present");
        assert_eq!(got.timestamp, 200);
        assert_eq!(got.drone_id, 2);
    }

    #[test]
    fn test_lww_older_timestamp_loses() {
        let mut map = PheromoneMap::new(DECAY_30S_NS);
        map.merge((0, 0, 0), PheromoneEntry::new(200, 2));
        let updated = map.merge((0, 0, 0), PheromoneEntry::new(100, 1));
        assert!(!updated);
        let got = map.get((0, 0, 0)).expect("entry present");
        assert_eq!(got.timestamp, 200);
        assert_eq!(got.drone_id, 2);
    }

    #[test]
    fn test_lww_equal_timestamp_higher_drone_id_wins() {
        let mut map = PheromoneMap::new(DECAY_30S_NS);
        map.merge((0, 0, 0), PheromoneEntry::new(100, 1));
        let updated = map.merge((0, 0, 0), PheromoneEntry::new(100, 2));
        assert!(updated);
        let got = map.get((0, 0, 0)).expect("entry present");
        assert_eq!(got.drone_id, 2);
        assert_eq!(got.timestamp, 100);
    }

    #[test]
    fn test_lww_equal_timestamp_lower_drone_id_loses() {
        let mut map = PheromoneMap::new(DECAY_30S_NS);
        map.merge((0, 0, 0), PheromoneEntry::new(100, 2));
        let updated = map.merge((0, 0, 0), PheromoneEntry::new(100, 1));
        assert!(!updated);
        let got = map.get((0, 0, 0)).expect("entry present");
        assert_eq!(got.drone_id, 2);
    }

    #[test]
    fn test_merge_idempotent() {
        let mut map = PheromoneMap::new(DECAY_30S_NS);
        map.merge((0, 0, 0), PheromoneEntry::new(100, 1));
        let second = map.merge((0, 0, 0), PheromoneEntry::new(100, 1));
        assert!(!second);
        assert_eq!(map.len(), 1);
        let got = map.get((0, 0, 0)).expect("entry present");
        assert_eq!(got.drone_id, 1);
        assert_eq!(got.timestamp, 100);
    }

    #[test]
    fn test_sweep_removes_stale_entries() {
        let mut map = PheromoneMap::new(DECAY_30S_NS);
        map.merge((1, 0, 0), PheromoneEntry::new(100, 1));
        map.merge((2, 0, 0), PheromoneEntry::new(DECAY_30S_NS, 1));
        let now = 100u64.saturating_add(DECAY_30S_NS).saturating_add(1);
        let removed = map.sweep_expired(now);
        assert_eq!(removed, 1);
        assert_eq!(map.get((1, 0, 0)), None);
        assert!(map.get((2, 0, 0)).is_some());
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn test_sweep_preserves_fresh_entries() {
        let mut map = PheromoneMap::new(DECAY_30S_NS);
        map.merge((0, 0, 0), PheromoneEntry::new(1_000_000_000, 1));
        let removed = map.sweep_expired(2_000_000_000);
        assert_eq!(removed, 0);
        assert!(map.get((0, 0, 0)).is_some());
    }

    #[test]
    fn test_intent_encode_decode_round_trip() {
        let msg = IntentMessage {
            drone_id: 7,
            x: 1.5,
            y: -2.25,
            z: 0.5,
            timestamp: 1_234_567_890,
        };
        let bytes = msg.encode();
        assert_eq!(bytes.len(), INTENT_WIRE_LEN);
        assert_eq!(INTENT_WIRE_LEN, 25, "C14: 1 tag byte + 24-byte body");
        assert_eq!(bytes[0], WIRE_VERSION, "byte 0 is the version tag");
        let decoded = IntentMessage::decode(&bytes).expect("round-trip decode");
        assert_eq!(decoded, msg);
    }

    #[test]
    fn test_wire_version_tag_is_v1_on_both_messages() {
        assert_eq!(WIRE_VERSION, 1);
        let intent = IntentMessage {
            drone_id: 3,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            timestamp: 9,
        };
        let node = GraphNodeMessage {
            drone_id: 3,
            peer_node_id: 4,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            timestamp: 9,
        };
        assert_eq!(intent.encode()[0], 1);
        assert_eq!(node.encode()[0], 1);
        // Tag 0 is never a version, so an all-zeros payload cannot decode.
        assert_ne!(WIRE_VERSION, 0);
    }

    #[test]
    fn test_intent_decode_rejects_wrong_length() {
        let msg = IntentMessage {
            drone_id: WIRE_VERSION as DroneId,
            x: 1.0,
            y: 2.0,
            z: 3.0,
            timestamp: 4,
        };
        let valid = msg.encode();
        assert!(
            IntentMessage::decode(&valid).is_some(),
            "control: valid frame decodes"
        );

        let legacy: Vec<u8> = valid[1..].to_vec();
        assert_eq!(legacy.len(), 24);
        assert_eq!(
            legacy[0], WIRE_VERSION,
            "adversarial: legacy byte 0 mimics the tag"
        );
        assert!(
            IntentMessage::decode(&legacy).is_none(),
            "24-byte legacy frame rejected"
        );

        assert!(IntentMessage::decode(&valid[..INTENT_WIRE_LEN - 1]).is_none());
        let mut long = valid.to_vec();
        long.push(0);
        assert_eq!(long.len(), 26);
        assert!(
            IntentMessage::decode(&long).is_none(),
            "26-byte frame rejected"
        );
        assert!(IntentMessage::decode(&[]).is_none());
    }

    #[test]
    fn test_intent_decode_rejects_unknown_version() {
        let msg = IntentMessage {
            drone_id: 7,
            x: 1.5,
            y: -2.25,
            z: 0.5,
            timestamp: 1_234_567_890,
        };
        let mut bytes = msg.encode();
        for bad_tag in [0u8, WIRE_VERSION + 1, 0x7F, 0xFF] {
            bytes[0] = bad_tag;
            assert!(
                IntentMessage::decode(&bytes).is_none(),
                "tag {bad_tag:#04x} must be rejected"
            );
            assert!(
                filter_incoming(&bytes, 1).is_none(),
                "callback filter must propagate the version rejection"
            );
        }
        bytes[0] = WIRE_VERSION;
        assert_eq!(IntentMessage::decode(&bytes), Some(msg));
    }

    #[test]
    fn test_intent_wire_format_is_little_endian() {
        let msg = IntentMessage {
            drone_id: 0x0403_0201,
            x: 1.0,
            y: 2.0,
            z: 3.0,
            timestamp: 0x0807_0605_0403_0201,
        };
        let bytes = msg.encode();
        assert_eq!(bytes[0], WIRE_VERSION);
        assert_eq!(&bytes[1..5], &[0x01, 0x02, 0x03, 0x04]);
        assert_eq!(&bytes[5..9], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[9..13], &2.0f32.to_le_bytes());
        assert_eq!(&bytes[13..17], &3.0f32.to_le_bytes());
        assert_eq!(
            &bytes[17..25],
            &[0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]
        );
    }

    #[test]
    fn test_filter_incoming_accepts_peer() {
        let peer = IntentMessage {
            drone_id: 7,
            x: 1.0,
            y: 2.0,
            z: 3.0,
            timestamp: 100,
        };
        let bytes = peer.encode();
        let got = filter_incoming(&bytes, 1).expect("peer must pass the filter");
        assert_eq!(got, peer);
    }

    #[test]
    fn test_filter_incoming_rejects_self() {
        let self_echo = IntentMessage {
            drone_id: 5,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            timestamp: 1,
        };
        let bytes = self_echo.encode();
        assert!(filter_incoming(&bytes, 5).is_none());
    }

    #[test]
    fn test_filter_incoming_rejects_malformed() {
        assert!(filter_incoming(&[0u8; 24], 1).is_none(), "legacy length");
        assert!(filter_incoming(&[0u8; 26], 1).is_none(), "one byte long");
        assert!(filter_incoming(&[], 1).is_none(), "empty");
        assert!(
            filter_incoming(&[0u8; INTENT_WIRE_LEN], 1).is_none(),
            "tag 0"
        );
    }

    #[test]
    fn test_graph_node_encode_decode_round_trip() {
        let msg = GraphNodeMessage {
            drone_id: 7,
            peer_node_id: 12_345,
            x: 1.5,
            y: -2.25,
            z: 0.5,
            timestamp: 1_234_567_890,
        };
        let bytes = msg.encode();
        assert_eq!(bytes.len(), GRAPH_NODE_WIRE_LEN);
        assert_eq!(GRAPH_NODE_WIRE_LEN, 29, "C14: 1 tag byte + 28-byte body");
        assert_eq!(bytes[0], WIRE_VERSION, "byte 0 is the version tag");
        assert_eq!(GraphNodeMessage::decode(&bytes), Some(msg));
    }

    #[test]
    fn test_graph_node_decode_rejects_wrong_length() {
        let msg = GraphNodeMessage {
            drone_id: WIRE_VERSION as DroneId,
            peer_node_id: 2,
            x: 1.0,
            y: 2.0,
            z: 3.0,
            timestamp: 4,
        };
        let valid = msg.encode();
        assert!(GraphNodeMessage::decode(&valid).is_some(), "control");

        let legacy: Vec<u8> = valid[1..].to_vec();
        assert_eq!(legacy.len(), 28);
        assert_eq!(
            legacy[0], WIRE_VERSION,
            "adversarial: legacy byte 0 mimics the tag"
        );
        assert!(
            GraphNodeMessage::decode(&legacy).is_none(),
            "28-byte legacy frame rejected"
        );

        assert!(GraphNodeMessage::decode(&valid[..GRAPH_NODE_WIRE_LEN - 2]).is_none());
        let mut long = valid.to_vec();
        long.push(0);
        assert_eq!(long.len(), 30);
        assert!(
            GraphNodeMessage::decode(&long).is_none(),
            "30-byte frame rejected"
        );
        assert!(GraphNodeMessage::decode(&[]).is_none());
    }

    #[test]
    fn test_graph_node_decode_rejects_unknown_version() {
        let msg = GraphNodeMessage {
            drone_id: 7,
            peer_node_id: 12_345,
            x: 1.5,
            y: -2.25,
            z: 0.5,
            timestamp: 1_234_567_890,
        };
        let mut bytes = msg.encode();
        for bad_tag in [0u8, WIRE_VERSION + 1, 0x7F, 0xFF] {
            bytes[0] = bad_tag;
            assert!(
                GraphNodeMessage::decode(&bytes).is_none(),
                "tag {bad_tag:#04x} must be rejected"
            );
            assert!(
                filter_incoming_graph(&bytes, 1).is_none(),
                "callback filter must propagate the version rejection"
            );
        }
        bytes[0] = WIRE_VERSION;
        assert_eq!(GraphNodeMessage::decode(&bytes), Some(msg));
    }

    #[test]
    fn test_graph_node_wire_format_is_little_endian() {
        let msg = GraphNodeMessage {
            drone_id: 0x0403_0201,
            peer_node_id: 0x0807_0605,
            x: 1.0,
            y: 2.0,
            z: 3.0,
            timestamp: 0x100F_0E0D_0C0B_0A09,
        };
        let bytes = msg.encode();
        assert_eq!(bytes[0], WIRE_VERSION);
        assert_eq!(&bytes[1..5], &[0x01, 0x02, 0x03, 0x04]);
        assert_eq!(&bytes[5..9], &[0x05, 0x06, 0x07, 0x08]);
        assert_eq!(&bytes[9..13], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[13..17], &2.0f32.to_le_bytes());
        assert_eq!(&bytes[17..21], &3.0f32.to_le_bytes());
        assert_eq!(
            &bytes[21..29],
            &[0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10]
        );
    }

    /// Seeded PRNG keeps the fuzz test deterministic without a rand dependency.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next_u64() % n
        }

        fn bytes(&mut self, len: usize) -> Vec<u8> {
            (0..len).map(|_| self.next_u64() as u8).collect()
        }
    }

    #[derive(Default, Debug)]
    struct FuzzTally {
        accepted: usize,
        rejected_len: usize,
        rejected_tag: usize,
    }

    trait WireMsg: Sized + std::fmt::Debug {
        const WIRE_LEN: usize;
        fn decode_bytes(bytes: &[u8]) -> Option<Self>;
        fn encode_vec(&self) -> Vec<u8>;
        fn sender(&self) -> DroneId;
        fn filter(bytes: &[u8], self_id: DroneId) -> Option<Self>;
    }

    impl WireMsg for IntentMessage {
        const WIRE_LEN: usize = INTENT_WIRE_LEN;
        fn decode_bytes(bytes: &[u8]) -> Option<Self> {
            IntentMessage::decode(bytes)
        }
        fn encode_vec(&self) -> Vec<u8> {
            self.encode().to_vec()
        }
        fn sender(&self) -> DroneId {
            self.drone_id
        }
        fn filter(bytes: &[u8], self_id: DroneId) -> Option<Self> {
            filter_incoming(bytes, self_id)
        }
    }

    impl WireMsg for GraphNodeMessage {
        const WIRE_LEN: usize = GRAPH_NODE_WIRE_LEN;
        fn decode_bytes(bytes: &[u8]) -> Option<Self> {
            GraphNodeMessage::decode(bytes)
        }
        fn encode_vec(&self) -> Vec<u8> {
            self.encode().to_vec()
        }
        fn sender(&self) -> DroneId {
            self.drone_id
        }
        fn filter(bytes: &[u8], self_id: DroneId) -> Option<Self> {
            filter_incoming_graph(bytes, self_id)
        }
    }

    fn check_frame<M: WireMsg>(bytes: &[u8], self_id: DroneId, tally: &mut FuzzTally) {
        let decoded = M::decode_bytes(bytes);
        let len_ok = bytes.len() == M::WIRE_LEN;
        let tag_ok = bytes.first() == Some(&WIRE_VERSION);
        assert_eq!(
            decoded.is_some(),
            len_ok && tag_ok,
            "accept-set mismatch: len={} tag={:?} decoded={:?}",
            bytes.len(),
            bytes.first(),
            decoded
        );
        let filtered = M::filter(bytes, self_id);
        match &decoded {
            Some(m) => {
                tally.accepted += 1;
                assert_eq!(
                    m.encode_vec(),
                    bytes,
                    "decode must be an exact inverse of encode"
                );
                let expect_pass = m.sender() != self_id;
                assert_eq!(
                    filtered.is_some(),
                    expect_pass,
                    "filter/decode disagreement"
                );
                if expect_pass {
                    // Compare bytes, not structs: random bodies can hold NaN, and NaN != NaN.
                    let passed = filtered.as_ref().expect("filter passed");
                    assert_eq!(
                        passed.encode_vec(),
                        bytes,
                        "filter must hand back the bit-exact decoded frame"
                    );
                }
            }
            None => {
                if !len_ok {
                    tally.rejected_len += 1;
                } else {
                    tally.rejected_tag += 1;
                }
                assert!(
                    filtered.is_none(),
                    "filter must never pass what decode rejects"
                );
            }
        }
    }

    #[test]
    fn test_wire_decode_fuzz_accept_set_is_exactly_versioned_frames() {
        const ITERATIONS: u64 = 60_000;
        const SEED: u64 = 0xC14_0000_2026_0929;
        let mut rng = SplitMix64(SEED);
        let mut intent_tally = FuzzTally::default();
        let mut graph_tally = FuzzTally::default();

        for i in 0..ITERATIONS {
            let self_id = rng.below(4) as DroneId;
            let payload: Vec<u8> = match i % 3 {
                0 => {
                    let len = rng.below(80) as usize;
                    rng.bytes(len)
                }
                1 => {
                    let mut frame: Vec<u8> = if rng.below(2) == 0 {
                        IntentMessage {
                            drone_id: rng.next_u64() as u32,
                            x: f32::from_bits(rng.next_u64() as u32),
                            y: f32::from_bits(rng.next_u64() as u32),
                            z: f32::from_bits(rng.next_u64() as u32),
                            timestamp: rng.next_u64(),
                        }
                        .encode()
                        .to_vec()
                    } else {
                        GraphNodeMessage {
                            drone_id: rng.next_u64() as u32,
                            peer_node_id: rng.next_u64() as u32,
                            x: f32::from_bits(rng.next_u64() as u32),
                            y: f32::from_bits(rng.next_u64() as u32),
                            z: f32::from_bits(rng.next_u64() as u32),
                            timestamp: rng.next_u64(),
                        }
                        .encode()
                        .to_vec()
                    };
                    match rng.below(5) {
                        0 => {
                            let idx = rng.below(frame.len() as u64) as usize;
                            frame[idx] ^= 1 << rng.below(8);
                        }
                        1 => {
                            let cut = rng.below(4) as usize;
                            frame.truncate(frame.len().saturating_sub(cut));
                        }
                        2 => {
                            let extra = rng.below(4) as usize;
                            frame.extend(rng.bytes(extra));
                        }
                        3 => frame[0] = rng.next_u64() as u8,
                        _ => {}
                    }
                    frame
                }
                _ => {
                    let len = if rng.below(2) == 0 {
                        INTENT_WIRE_LEN
                    } else {
                        GRAPH_NODE_WIRE_LEN
                    };
                    let mut frame = rng.bytes(len);
                    frame[0] = WIRE_VERSION;
                    frame
                }
            };

            check_frame::<IntentMessage>(&payload, self_id, &mut intent_tally);
            check_frame::<GraphNodeMessage>(&payload, self_id, &mut graph_tally);
        }

        for (name, t) in [("intent", &intent_tally), ("graph", &graph_tally)] {
            assert!(t.accepted > 0, "{name}: no frame ever accepted — {t:?}");
            assert!(t.rejected_len > 0, "{name}: no length rejection — {t:?}");
            assert!(t.rejected_tag > 0, "{name}: no version rejection — {t:?}");
        }
    }

    #[test]
    fn test_filter_incoming_graph_accepts_peer() {
        let peer = GraphNodeMessage {
            drone_id: 7,
            peer_node_id: 1,
            x: 1.0,
            y: 2.0,
            z: 3.0,
            timestamp: 100,
        };
        assert_eq!(
            filter_incoming_graph(&peer.encode(), 1),
            Some(peer),
            "peer must pass"
        );
    }

    #[test]
    fn test_filter_incoming_graph_rejects_self() {
        let self_echo = GraphNodeMessage {
            drone_id: 5,
            peer_node_id: 99,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            timestamp: 1,
        };
        assert!(filter_incoming_graph(&self_echo.encode(), 5).is_none());
    }

    #[test]
    fn test_filter_incoming_graph_rejects_malformed() {
        assert!(
            filter_incoming_graph(&[0u8; 28], 1).is_none(),
            "legacy length"
        );
        assert!(
            filter_incoming_graph(&[0u8; 30], 1).is_none(),
            "one byte long"
        );
        assert!(filter_incoming_graph(&[], 1).is_none(), "empty");
        assert!(
            filter_incoming_graph(&[0u8; GRAPH_NODE_WIRE_LEN], 1).is_none(),
            "tag 0"
        );
    }

    fn make_graph_msg(
        drone_id: DroneId,
        id: u32,
        pos: [f32; 3],
        ts: Timestamp,
    ) -> GraphNodeMessage {
        GraphNodeMessage {
            drone_id,
            peer_node_id: id,
            x: pos[0],
            y: pos[1],
            z: pos[2],
            timestamp: ts,
        }
    }

    #[test]
    fn test_peer_graph_nodes_empty_at_init() {
        let store = PeerGraphNodes::new();
        assert_eq!(store.len(), 0);
        assert!(store.is_empty());
        assert!(store.get((1, 1)).is_none());
    }

    #[test]
    fn test_peer_graph_nodes_merge_by_identity_key() {
        let mut store = PeerGraphNodes::new();
        let msg = make_graph_msg(2, 17, [1.0, 2.0, 3.0], 100);
        assert!(store.merge(&msg), "first insert returns true");
        assert_eq!(store.len(), 1);
        let rec = store.get((2, 17)).expect("entry present");
        assert_eq!(rec.position, [1.0, 2.0, 3.0]);
        assert_eq!(rec.timestamp, 100);
    }

    #[test]
    fn test_peer_graph_nodes_duplicate_identity_is_noop() {
        let mut store = PeerGraphNodes::new();
        store.merge(&make_graph_msg(2, 17, [1.0, 2.0, 3.0], 100));
        let rewrite = make_graph_msg(2, 17, [99.0, 99.0, 99.0], 500);
        assert!(!store.merge(&rewrite), "duplicate returns false");
        let rec = store.get((2, 17)).unwrap();
        assert_eq!(rec.position, [1.0, 2.0, 3.0], "first-write-wins");
        assert_eq!(rec.timestamp, 100);
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn test_peer_graph_nodes_distinct_peers_same_position_both_stored() {
        let mut store = PeerGraphNodes::new();
        store.merge(&make_graph_msg(2, 17, [5.0, 0.0, 0.0], 100));
        store.merge(&make_graph_msg(3, 42, [5.0, 0.0, 0.0], 200));
        assert_eq!(store.len(), 2);
        assert!(store.get((2, 17)).is_some());
        assert!(store.get((3, 42)).is_some());
    }

    #[test]
    fn test_peer_graph_nodes_len_counts_all_peers() {
        let mut store = PeerGraphNodes::new();
        store.merge(&make_graph_msg(2, 1, [0.0, 0.0, 0.0], 1));
        store.merge(&make_graph_msg(2, 2, [1.0, 0.0, 0.0], 2));
        store.merge(&make_graph_msg(3, 1, [2.0, 0.0, 0.0], 3));
        store.merge(&make_graph_msg(4, 1, [3.0, 0.0, 0.0], 4));
        assert_eq!(store.len(), 4);
    }

    #[test]
    fn test_swarm_state_test_hooks_record_publish_without_session() {
        let state = SwarmState::new_for_test(1);
        let msg = make_graph_msg(1, 7, [1.0, 2.0, 3.0], 100);
        state
            .publish_graph_node(&msg)
            .expect("publish on hermetic state must be Ok");
        let log = state.published_graph_nodes_for_test();
        assert_eq!(log, vec![msg]);
    }

    #[test]
    fn test_swarm_state_inject_graph_and_drain_round_trip() {
        let state = SwarmState::new_for_test(1);
        let a = make_graph_msg(2, 1, [0.0, 0.0, 0.0], 10);
        let b = make_graph_msg(3, 1, [1.0, 0.0, 0.0], 20);
        state.inject_graph_node_for_test(a);
        state.inject_graph_node_for_test(b);
        let drained = state.drain_graph_nodes();
        assert_eq!(drained.len(), 2);
        assert!(drained.contains(&a));
        assert!(drained.contains(&b));
        assert!(state.drain_graph_nodes().is_empty(), "second drain empty");
    }

    #[test]
    #[ignore]
    fn test_swarm_cross_session_intent_exchange() {
        use std::time::{Duration, Instant};

        let net = IsolatedTestNet::claim();
        let drone_a =
            SwarmState::new_isolated_for_test(1, &net).expect("drone A session must open");
        let drone_b =
            SwarmState::new_isolated_for_test(2, &net).expect("drone B session must open");

        // Give the sessions time to discover each other before publishing.
        std::thread::sleep(Duration::from_millis(500));

        let msg_a_to_b = IntentMessage {
            drone_id: 1,
            x: 10.0,
            y: 20.0,
            z: 30.0,
            timestamp: 111,
        };
        let msg_b_to_a = IntentMessage {
            drone_id: 2,
            x: -10.0,
            y: -20.0,
            z: -30.0,
            timestamp: 222,
        };
        drone_a.publish(&msg_a_to_b).expect("A publish");
        drone_b.publish(&msg_b_to_a).expect("B publish");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut received_by_a: Vec<IntentMessage> = Vec::new();
        let mut received_by_b: Vec<IntentMessage> = Vec::new();
        while Instant::now() < deadline {
            received_by_a.extend(drone_a.drain());
            received_by_b.extend(drone_b.drain());
            if !received_by_a.is_empty() && !received_by_b.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }

        assert!(
            received_by_a.contains(&msg_b_to_a),
            "drone A must receive B's intent; got {:?}",
            received_by_a
        );
        assert!(
            received_by_b.contains(&msg_a_to_b),
            "drone B must receive A's intent; got {:?}",
            received_by_b
        );
        assert!(
            !received_by_a.iter().any(|m| m.drone_id == 1),
            "own-drone filter failed on A: {:?}",
            received_by_a
        );
        assert!(
            !received_by_b.iter().any(|m| m.drone_id == 2),
            "own-drone filter failed on B: {:?}",
            received_by_b
        );
        assert!(
            received_by_a.iter().all(|m| m.drone_id == 2),
            "non-partner intent in A's inbox — net isolation broken: {received_by_a:?}"
        );
        assert!(
            received_by_b.iter().all(|m| m.drone_id == 1),
            "non-partner intent in B's inbox — net isolation broken: {received_by_b:?}"
        );
    }

    #[test]
    #[ignore]
    fn test_swarm_cross_session_graph_exchange() {
        use std::time::{Duration, Instant};

        let net = IsolatedTestNet::claim();
        let drone_a =
            SwarmState::new_isolated_for_test(1, &net).expect("drone A session must open");
        let drone_b =
            SwarmState::new_isolated_for_test(2, &net).expect("drone B session must open");
        std::thread::sleep(Duration::from_millis(500));

        let a_node = GraphNodeMessage {
            drone_id: 1,
            peer_node_id: 10,
            x: 5.0,
            y: 0.0,
            z: 0.0,
            timestamp: 1_000,
        };
        let b_node = GraphNodeMessage {
            drone_id: 2,
            peer_node_id: 20,
            x: 5.0,
            y: 0.0,
            z: 0.0,
            timestamp: 1_000 + 1,
        };
        drone_a.publish_graph_node(&a_node).expect("A publish");
        drone_b.publish_graph_node(&b_node).expect("B publish");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut received_by_a: Vec<GraphNodeMessage> = Vec::new();
        let mut received_by_b: Vec<GraphNodeMessage> = Vec::new();
        while Instant::now() < deadline {
            received_by_a.extend(drone_a.drain_graph_nodes());
            received_by_b.extend(drone_b.drain_graph_nodes());
            if !received_by_a.is_empty() && !received_by_b.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }

        assert!(
            received_by_a.contains(&b_node),
            "drone A must receive B's graph-node at (5,0,0); got {:?}",
            received_by_a
        );
        assert!(
            received_by_b.contains(&a_node),
            "drone B must receive A's graph-node at (5,0,0); got {:?}",
            received_by_b
        );
        assert!(
            !received_by_a.iter().any(|m| m.drone_id == 1),
            "own-drone graph filter failed on A: {:?}",
            received_by_a
        );
        assert!(
            !received_by_b.iter().any(|m| m.drone_id == 2),
            "own-drone graph filter failed on B: {:?}",
            received_by_b
        );
        assert!(
            received_by_a.iter().all(|m| m.drone_id == 2),
            "non-partner node in A's inbox — net isolation broken: {received_by_a:?}"
        );
        assert!(
            received_by_b.iter().all(|m| m.drone_id == 1),
            "non-partner node in B's inbox — net isolation broken: {received_by_b:?}"
        );

        let mut peers_a = PeerGraphNodes::new();
        for m in &received_by_a {
            peers_a.merge(m);
        }
        assert!(peers_a.get((2, 20)).is_some());

        let mut peers_b = PeerGraphNodes::new();
        for m in &received_by_b {
            peers_b.merge(m);
        }
        assert!(peers_b.get((1, 10)).is_some());
    }

    /// Tagged all-zeros frame; it must decode to drone_id 0 for the isolation asserts to count.
    fn versioned_zero_graph_payload() -> Vec<u8> {
        let mut p = vec![0u8; GRAPH_NODE_WIRE_LEN];
        p[0] = WIRE_VERSION;
        assert_eq!(
            GraphNodeMessage::decode(&p).map(|m| m.drone_id),
            Some(0),
            "symptom payload must decode to drone_id 0"
        );
        p
    }

    #[test]
    #[ignore]
    fn test_swarm_isolated_cross_session_excludes_foreign_flood() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::{Duration, Instant};
        use zenoh::Wait;

        let net = IsolatedTestNet::claim();
        let drone_a = SwarmState::new_isolated_for_test(1, &net).expect("drone A isolated session");
        let drone_b = SwarmState::new_isolated_for_test(2, &net).expect("drone B isolated session");

        let stop = Arc::new(AtomicBool::new(false));
        let foreign_puts = Arc::new(AtomicUsize::new(0));
        let foreign = {
            let stop = stop.clone();
            let foreign_puts = foreign_puts.clone();
            std::thread::spawn(move || {
                let s = zenoh::open(zenoh::Config::default())
                    .wait()
                    .expect("foreign default-config session");
                let p = s
                    .declare_publisher(GRAPH_KEY_EXPR)
                    .wait()
                    .expect("foreign publisher");
                while !stop.load(Ordering::Relaxed) {
                    if p.put(versioned_zero_graph_payload()).wait().is_ok() {
                        foreign_puts.fetch_add(1, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_micros(150));
                }
            })
        };

        std::thread::sleep(Duration::from_millis(500));

        let a_node = GraphNodeMessage {
            drone_id: 1,
            peer_node_id: 10,
            x: 5.0,
            y: 0.0,
            z: 0.0,
            timestamp: 1_000,
        };
        let b_node = GraphNodeMessage {
            drone_id: 2,
            peer_node_id: 20,
            x: 5.0,
            y: 0.0,
            z: 0.0,
            timestamp: 1_001,
        };
        drone_a.publish_graph_node(&a_node).expect("A publish");
        drone_b.publish_graph_node(&b_node).expect("B publish");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut received_by_a: Vec<GraphNodeMessage> = Vec::new();
        let mut received_by_b: Vec<GraphNodeMessage> = Vec::new();
        while Instant::now() < deadline {
            received_by_a.extend(drone_a.drain_graph_nodes());
            received_by_b.extend(drone_b.drain_graph_nodes());
            if received_by_a.contains(&b_node) && received_by_b.contains(&a_node) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        received_by_a.extend(drone_a.drain_graph_nodes());
        received_by_b.extend(drone_b.drain_graph_nodes());

        stop.store(true, Ordering::Relaxed);
        let _ = foreign.join();

        assert!(
            foreign_puts.load(Ordering::Relaxed) > 0,
            "foreign all-zeros flood never transmitted — the isolation assertions would be vacuous"
        );

        assert!(
            received_by_a.contains(&b_node),
            "drone A must receive B's exact node; got {received_by_a:?}"
        );
        assert!(
            received_by_b.contains(&a_node),
            "drone B must receive A's exact node; got {received_by_b:?}"
        );
        let a_zero = received_by_a.iter().filter(|m| m.drone_id == 0).count();
        let b_zero = received_by_b.iter().filter(|m| m.drone_id == 0).count();
        assert_eq!(
            a_zero, 0,
            "foreign drone_id==0 flood leaked into A's inbox ({a_zero} nodes) — isolation failed"
        );
        assert_eq!(
            b_zero, 0,
            "foreign drone_id==0 flood leaked into B's inbox ({b_zero} nodes) — isolation failed"
        );
        assert!(
            !received_by_a.iter().any(|m| m.drone_id == 1),
            "own-drone graph filter failed on A: {received_by_a:?}"
        );
        assert!(
            !received_by_b.iter().any(|m| m.drone_id == 2),
            "own-drone graph filter failed on B: {received_by_b:?}"
        );
        assert!(
            received_by_a.iter().all(|m| m.drone_id == 2),
            "non-partner node in A's inbox — net isolation broken: {received_by_a:?}"
        );
        assert!(
            received_by_b.iter().all(|m| m.drone_id == 1),
            "non-partner node in B's inbox — net isolation broken: {received_by_b:?}"
        );
    }

    #[test]
    #[ignore]
    fn test_swarm_isolated_graph_exchange_survives_contention() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::{Duration, Instant};
        use zenoh::Wait;

        const REAL_PEERS: usize = 6;
        const GARBAGE_PEERS: usize = 4;
        const ITERATIONS: usize = 25;
        /// drone_id the same-length garbage frame (tag, then bytes 1..=28) decodes to.
        const GARBAGE_PATTERN_DRONE_ID: DroneId = 0x0403_0201;
        /// drone_id a future-version frame would carry if the version tag check were removed.
        const FUTURE_VERSION_DRONE_ID: DroneId = 0x4433_2211;

        let net = IsolatedTestNet::claim();
        let drone_a = SwarmState::new_isolated_for_test(1, &net).expect("drone A isolated session");
        let drone_b = SwarmState::new_isolated_for_test(2, &net).expect("drone B isolated session");

        let stop = Arc::new(AtomicBool::new(false));
        let contention_puts = Arc::new(AtomicUsize::new(0));
        let foreign_puts = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();

        for k in 0..REAL_PEERS {
            let stop = stop.clone();
            let contention_puts = contention_puts.clone();
            let net = net.clone();
            handles.push(std::thread::spawn(move || {
                let peer_id = (100 + k) as DroneId;
                let peer = SwarmState::new_isolated_for_test(peer_id, &net)
                    .expect("isolated real peer session");
                let mut ctr: u32 = 0;
                while !stop.load(Ordering::Relaxed) {
                    let node = GraphNodeMessage {
                        drone_id: peer_id,
                        peer_node_id: ctr,
                        x: k as f32,
                        y: ctr as f32 * 0.1,
                        z: 1.0,
                        timestamp: 5_000 + ctr as u64,
                    };
                    if peer.publish_graph_node(&node).is_ok() {
                        contention_puts.fetch_add(1, Ordering::Relaxed);
                    }
                    let _ = peer.drain_graph_nodes(); // keep its inbox bounded
                    ctr = ctr.wrapping_add(1);
                    std::thread::sleep(Duration::from_micros(300));
                }
            }));
        }

        // In-network garbage only: an all-zeros frame decodes to drone_id 0, which is not filtered.
        for k in 0..GARBAGE_PEERS {
            let stop = stop.clone();
            let contention_puts = contention_puts.clone();
            let net = net.clone();
            handles.push(std::thread::spawn(move || {
                let s = zenoh::open(net.config())
                    .wait()
                    .expect("isolated garbage session");
                let p = s
                    .declare_publisher(GRAPH_KEY_EXPR)
                    .wait()
                    .expect("isolated garbage publisher");
                let mut ctr: u32 = 0;
                while !stop.load(Ordering::Relaxed) {
                    let payload: Vec<u8> = match (k + ctr as usize) % 3 {
                        0 => {
                            let mut f = vec![WIRE_VERSION];
                            f.extend(1..=(GRAPH_NODE_WIRE_LEN - 1) as u8);
                            f
                        }
                        1 => vec![0xABu8; 16], // wrong length -> dropped at decode
                        _ => {
                            let mut f = vec![WIRE_VERSION + 1, 0x11, 0x22, 0x33, 0x44];
                            f.resize(GRAPH_NODE_WIRE_LEN, 0x55);
                            f
                        }
                    };
                    if p.put(payload).wait().is_ok() {
                        contention_puts.fetch_add(1, Ordering::Relaxed);
                    }
                    ctr = ctr.wrapping_add(1);
                    std::thread::sleep(Duration::from_micros(150));
                }
            }));
        }

        {
            let stop = stop.clone();
            let foreign_puts = foreign_puts.clone();
            handles.push(std::thread::spawn(move || {
                let s = zenoh::open(zenoh::Config::default())
                    .wait()
                    .expect("foreign default-config session");
                let p = s
                    .declare_publisher(GRAPH_KEY_EXPR)
                    .wait()
                    .expect("foreign publisher");
                while !stop.load(Ordering::Relaxed) {
                    if p.put(versioned_zero_graph_payload()).wait().is_ok() {
                        foreign_puts.fetch_add(1, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_micros(150));
                }
            }));
        }

        std::thread::sleep(Duration::from_millis(500));

        let mut a_drops = 0usize;
        let mut b_drops = 0usize;
        let mut zero_nodes_at_a = 0usize;
        let mut zero_nodes_at_b = 0usize;
        let mut garbage_pattern_arrivals = 0usize;
        let mut peer_node_arrivals = 0usize;
        let mut future_version_arrivals = 0usize;
        let mut note_arrival = |m: &GraphNodeMessage| {
            if m.drone_id == GARBAGE_PATTERN_DRONE_ID {
                garbage_pattern_arrivals += 1;
            }
            if m.drone_id == FUTURE_VERSION_DRONE_ID {
                future_version_arrivals += 1;
            }
            if (100..100 + REAL_PEERS as DroneId).contains(&m.drone_id) {
                peer_node_arrivals += 1;
            }
        };
        for i in 0..ITERATIONS {
            let a_node = GraphNodeMessage {
                drone_id: 1,
                peer_node_id: 1000 + i as u32,
                x: 5.0,
                y: 0.0,
                z: 0.0,
                timestamp: 1_000 + i as u64,
            };
            let b_node = GraphNodeMessage {
                drone_id: 2,
                peer_node_id: 2000 + i as u32,
                x: 5.0,
                y: 0.0,
                z: 0.0,
                timestamp: 1_000 + i as u64,
            };
            for m in drone_a.drain_graph_nodes() {
                if m.drone_id == 0 {
                    zero_nodes_at_a += 1;
                }
                note_arrival(&m);
            }
            for m in drone_b.drain_graph_nodes() {
                if m.drone_id == 0 {
                    zero_nodes_at_b += 1;
                }
                note_arrival(&m);
            }

            drone_a.publish_graph_node(&a_node).expect("A publish");
            drone_b.publish_graph_node(&b_node).expect("B publish");

            let deadline = Instant::now() + Duration::from_secs(5);
            let mut got_a = false;
            let mut got_b = false;
            while Instant::now() < deadline {
                for m in drone_a.drain_graph_nodes() {
                    if m.drone_id == 0 {
                        zero_nodes_at_a += 1;
                    }
                    note_arrival(&m);
                    if m == b_node {
                        got_a = true;
                    }
                }
                for m in drone_b.drain_graph_nodes() {
                    if m.drone_id == 0 {
                        zero_nodes_at_b += 1;
                    }
                    note_arrival(&m);
                    if m == a_node {
                        got_b = true;
                    }
                }
                if got_a && got_b {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            if !got_a {
                a_drops += 1;
            }
            if !got_b {
                b_drops += 1;
            }
        }

        stop.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }

        assert!(
            contention_puts.load(Ordering::Relaxed) > 0,
            "in-network contention sources never transmitted — drops==0 would be vacuous"
        );
        assert!(
            foreign_puts.load(Ordering::Relaxed) > 0,
            "foreign all-zeros flood never transmitted — the zero-node isolation assertion would be vacuous"
        );

        assert_eq!(
            a_drops + b_drops,
            0,
            "graph exchange dropped under in-network contention (A={a_drops}, B={b_drops})"
        );
        assert_eq!(
            zero_nodes_at_a + zero_nodes_at_b,
            0,
            "foreign drone_id==0 all-zeros flood leaked into a real drone's inbox \
             (A={zero_nodes_at_a}, B={zero_nodes_at_b}) — isolation failed. The all-zeros \
             flood runs on a FOREIGN default-config session; isolation must keep its \
             drone_id==0 nodes out of A and B entirely (see the [SA-1] reconciliation on \
             this fn for why all-zeros is foreign, not in-network)"
        );
        // Both sources send thousands of messages per run, so one arrival is a safe bar.
        assert!(
            garbage_pattern_arrivals > 0,
            "no garbage-pattern node (drone_id == {GARBAGE_PATTERN_DRONE_ID:#010x}) ever \
             reached A or B — the garbage flood is not on the pair's claimed net \
             (dead-group hollowing)"
        );
        assert!(
            peer_node_arrivals > 0,
            "no real-peer node (drone_id in 100..{}) ever reached A or B — the peer load \
             is not on the pair's claimed net (dead-group hollowing)",
            100 + REAL_PEERS
        );
        assert_eq!(
            future_version_arrivals,
            0,
            "a future-version (tag {}) frame decoded and reached A or B — the C14 \
             version check is not rejecting unknown tags on the live fabric",
            WIRE_VERSION + 1
        );
    }
}
