// Prompt assembly and the constrained action grammar — port of
// release/flame/flame/llm/prompt.py. The same prompt is given to every backend;
// what changes between methods is only how the field belief is represented.

export const SYSTEM_PROMPT = (
  'You are an embodied spatial process reasoning agent. Use only QUESTION, ROBOT_STATE, '
  + 'VALID_REGIONS, SCENE_GRAPH_JSON, FACTUAL_MEMORY, and, when supplied, COUNTERFACTUAL_MEMORY. '
  + 'The posterior mean estimates the spatial process, while posterior variance represents '
  + 'epistemic uncertainty from sparse observations. The scene graph and memories may be '
  + 'incomplete.\n'
  + 'Navigate: Select one identifier from VALID_REGIONS only when additional evidence may change '
  + 'the answer. A deterministic planner computes a collision free path, collects process '
  + 'measurements and RGB D observations, and updates the scene graph and field belief. Do not '
  + 'invent regions, coordinates, or paths.\n'
  + '{"action":"navigate","region_id":"<valid region>"}\n'
  + 'Answer: Return the final grounded response and terminate the interaction.\n'
  + '{"action":"answer","answer":"<grounded response>"}\n'
  + 'Do not invent rooms, objects, sources, measurements, field values, spatial relations, or '
  + 'intervention effects. Respect the candidate set specified in the question. Numerical answers '
  + 'must include units and only supported precision. Navigate only when unresolved evidence may '
  + 'alter the conclusion. For counterfactual questions, compare COUNTERFACTUAL_MEMORY with '
  + 'FACTUAL_MEMORY and describe the change as predicted rather than physically observed. '
  + 'Return exactly one valid JSON action and no additional text.'
);

export const MEMORY_PLACEHOLDER = '<|memory|>';

export const DEFAULT_DEMONSTRATIONS = [
  ['Which room is the access point in?',
    '{"action":"answer","answer":"The access point is in Room_2, near (4.20, 8.10) m, where the posterior mean peaks at -31.40 dBm."}'],
  ['Is the signal stronger in Room_1 or Room_4?',
    '{"action":"answer","answer":"Room_1 is stronger, averaging -48.30 dBm against -61.70 dBm in Room_4, a difference of 13.40 dB."}'],
  ['How much of the floor area is above -55 dBm?',
    '{"action":"navigate","region_id":"Room_3"}'],
  ['Which region is the belief least certain about?',
    '{"action":"answer","answer":"Room_3 is the least certain, with a posterior standard deviation of 6.10 dB against 1.80 dB in the best sampled region."}'],
  ['What happens in Room_5 if the access point moves to the corridor?',
    '{"action":"answer","answer":"The counterfactual memory predicts Room_5 improving from -62.00 dBm to -44.00 dBm, an 18.00 dB gain, because the predicted path is shorter and crosses one fewer wall. This is a prediction, not a measurement."}'],
].map(([question, action]) => ({ question, action, render: () => `QUESTION: ${question}\nACTION: ${action}` }));

/**
 * Examples for the website's lab demo, taken from a held-out FLaME-Sim home (test split, seed 5216,
 * nine rooms) so that no room, coordinate or value of the lab appears in the prompt. The paper's own
 * demonstrations (DEFAULT_DEMONSTRATIONS, kept identical to the release code) describe the lab.
 */
export const SITE_EXAMPLES_HEADER = 'EXAMPLES (from a different home; use its format, never its rooms or values):';
export const SITE_DEMONSTRATIONS = [
  ['Which room is the access point in?',
    '{"action":"answer","answer":"The access point is in Room_4 (living room), near (1.60, 5.57) m, where the posterior mean peaks at -26.40 dBm."}'],
  ['Is the signal stronger in Room_2 or Room_9?',
    '{"action":"answer","answer":"Room_2 is stronger, averaging -36.40 dBm against -64.56 dBm in Room_9, a difference of 28.16 dB."}'],
  ['How much of the floor area is above -55 dBm?',
    '{"action":"navigate","region_id":"Room_7"}'],
  ['Which region is the belief least certain about?',
    '{"action":"answer","answer":"Room_9 is the least certain, with a posterior standard deviation of 5.96 dB against 1.02 dB in the best sampled room, Room_2."}'],
  ['What happens in Room_3 if the access point moves there?',
    '{"action":"answer","answer":"The counterfactual memory predicts Room_3 improving from -57.55 dBm to -38.03 dBm, a 19.52 dB gain, while Room_4 drops by 12.98 dB. This is a prediction, not a measurement."}'],
].map(([question, action]) => ({ question, action, render: () => `QUESTION: ${question}\nACTION: ${action}` }));

/** ROBOT_STATE line, as data_plane.RobotState.describe(). */
export function describeRobot({ x, y, theta = 0, remaining, measurements, travelled }) {
  return `pose=(${x.toFixed(2)}, ${y.toFixed(2)}, ${theta.toFixed(2)} rad) remaining_steps=${remaining} `
    + `measurements=${measurements} travelled=${travelled.toFixed(1)} m`;
}

/** Scene graph JSON as scene_graph.SceneGraph.to_json() (compact separators). */
export function sceneGraphJSON(world, { observedRooms = null, maxObjects = 40 } = {}) {
  const r2 = (v) => Math.round(v * 100) / 100;
  const rooms = world.rooms.filter((r) => !observedRooms || observedRooms.has(r.id));
  const nodes = rooms.map((r) => {
    const [x0, y0, x1, y1] = r.bbox;
    return { id: r.id, type: 'region', label: r.name ? `${r.id} (${r.name})` : r.id, centroid: [r2(r.centroid[0]), r2(r.centroid[1])], extent: [r2(x1 - x0), r2(y1 - y0)], observations: 1, provisional: false };
  });
  const ids = new Set(rooms.map((r) => r.id));
  const objs = world.objects.filter((o) => !o.room || ids.has(o.room)).slice(0, maxObjects);
  for (const o of objs) {
    const [x0, y0, x1, y1] = o.rect;
    nodes.push({ id: o.id, type: 'object', label: o.label, centroid: [r2((x0 + x1) / 2), r2((y0 + y1) / 2)], extent: [r2(x1 - x0), r2(y1 - y0)], observations: 3, provisional: false });
  }
  const edges = objs.filter((o) => o.room).map((o) => ({ from: o.room, to: o.id, relation: 'contains' }));
  for (const d of world.doors || []) {
    const [a, b] = d.rooms;
    const ra = typeof a === 'number' ? `Room_${a}` : a, rb = typeof b === 'number' ? `Room_${b}` : b;
    if (ids.has(ra) && ids.has(rb)) edges.push({ from: ra, to: rb, relation: 'connected' });
  }
  return JSON.stringify({ nodes, edges });
}

/**
 * Assemble the context chi_t for one step.
 * Returns { system, user, text } — `text` is the single-string render of PromptParts.render().
 */
export function buildPrompt({ question, robotState, validRegions, sceneGraph, factual, counterfactual = [], demonstrations = DEFAULT_DEMONSTRATIONS, examplesHeader = 'EXAMPLES (one representative scene):', placeholders = false }) {
  const deco = (lines) => (placeholders ? lines.map((l) => `${MEMORY_PLACEHOLDER} ${l}`) : lines);
  const blocks = [];
  if (demonstrations.length) {
    blocks.push(examplesHeader);
    for (const d of demonstrations) blocks.push(d.render());
    blocks.push('');
  }
  blocks.push(`QUESTION: ${question}`);
  blocks.push(`ROBOT_STATE: ${robotState}`);
  blocks.push('VALID_REGIONS: ' + validRegions.join(', '));
  blocks.push('SCENE_GRAPH_JSON: ' + sceneGraph);
  blocks.push('FACTUAL_MEMORY:');
  blocks.push(...deco(factual));
  if (counterfactual.length) { blocks.push('COUNTERFACTUAL_MEMORY:'); blocks.push(...deco(counterfactual)); }
  blocks.push('ACTION:');
  const user = blocks.join('\n');
  return { system: SYSTEM_PROMPT, user, text: [SYSTEM_PROMPT, '', user].join('\n') };
}

/** Rough token estimate (~4 chars/token) for UI display. */
export const estimateTokens = (s) => Math.ceil(s.length / 4);

// ---------------------------------------------------------------------------
// FLaME web agent (fine-tuned backend): the paper prompt plus one extra action,
// a call to a deterministic belief tool. Tools read only the agent's readings, the
// mapped geometry and its belief (src/engine/tools.js). The site and the SFT data
// generator build this prompt through the same function, so they are byte-identical.

export const TOOL_NAMES = ['room_stats', 'rank_rooms', 'coverage', 'locate_source', 'fit_path_loss', 'counterfactual', 'explain'];

export const TOOL_SPEC = (
  'Tool: Call a deterministic belief tool when the answer needs a number, a ranking, a source location or a '
  + 'predicted change. Tools read only your readings, the mapped geometry and your belief. Their latest results '
  + 'are listed in TOOL_RESULTS and are recomputed after every navigation. At most 4 tool calls per question.\n'
  + '{"action":"tool","name":"<tool>","args":{...}}\n'
  + 'room_stats {"room"}: belief mean, uncertainty, readings and coverage of one region.\n'
  + 'rank_rooms {"metric":"mean|coverage|sigma","order":"desc|asc","rooms":[...],"threshold_dbm":-55}: regions ranked by '
  + 'belief mean, by coverage above a threshold, or by belief uncertainty; rooms and threshold_dbm are optional.\n'
  + 'coverage {"threshold_dbm","room"}: fraction of the floor, or of one region, above a threshold; room is optional.\n'
  + 'locate_source {}: most likely source position and region.\n'
  + 'fit_path_loss {}: effective path-loss exponent of the floor.\n'
  + 'counterfactual {"intervention":{"type":"move_source|add_source|remove_source|change_power|open_door|close_door",'
  + '"room","from_room","door","delta_db"},"room"}: predicted change per region; give only the fields the edit needs.\n'
  + 'explain {"room","compare"}: distance and wall losses from the estimated source to a region; compare is optional.\n'
  + 'Evidence: "insufficient" means navigate to the result\'s next_region; "sufficient" or "limited" (the sensing '
  + 'budget for this answer is spent) means answer now from the latest result. Always answer when no steps remain.'
);

export const AGENT_SYSTEM_PROMPT = `${SYSTEM_PROMPT}\n${TOOL_SPEC}`;

/** Prompt configuration of the fine-tuned agent (short: compact descriptors, small cap, no demonstrations). */
export const AGENT_PROMPT_CONFIG = { fmt: 'compact', cap: 24, maxObjects: 12, toolCap: 4 };

/**
 * Agent prompt = buildPrompt() + TOOL_RESULTS (one line per distinct tool call, latest result).
 * Returns { system, user, text } like buildPrompt.
 */
export function buildAgentPrompt({ question, robotState, validRegions, sceneGraph, factual, counterfactual = [], toolResults = [],
  toolCalls = 0, toolCap = AGENT_PROMPT_CONFIG.toolCap, demonstrations = [] }) {
  const p = buildPrompt({ question, robotState, validRegions, sceneGraph, factual, counterfactual, demonstrations });
  const head = p.user.replace(/\nACTION:$/, '');
  const tr = [`TOOL_RESULTS (calls used ${toolCalls}/${toolCap}):`, ...(toolResults.length ? toolResults : ['none'])];
  const user = `${head}\n${tr.join('\n')}\nACTION:`;
  return { system: AGENT_SYSTEM_PROMPT, user, text: [AGENT_SYSTEM_PROMPT, '', user].join('\n') };
}
