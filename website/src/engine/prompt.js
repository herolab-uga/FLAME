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

/**
 * Examples that show the robot measuring before it answers, for the small in-browser models. Same held-out
 * home (sim-complex-5216, session seed 7, no readings at the start); the memory lines are the engine's own
 * full-format room tokens at each stage (computed with src/engine/session.js, not written by hand): both
 * rooms unmeasured, then after the robot measured Room_9, then after Room_2 as well. Without such examples
 * a small model sees only answers and never moves the robot.
 */
const EX_Q = 'Is the signal stronger in Room_2 or Room_9?';
const EX_TOK = {
  start: ['[token=2 type=room parent=0 label=Room_2 center=(9.80,2.40) extent=(4.60,4.60) mean=-70.00 std=0.00 min=-70.00 max=-70.00 uncertainty_mean=10.00 uncertainty_max=10.00]',
    '[token=9 type=room parent=0 label=Room_9 center=(13.00,10.50) extent=(5.00,4.40) mean=-70.00 std=0.00 min=-70.00 max=-70.00 uncertainty_mean=10.00 uncertainty_max=10.00]'],
  room9: ['[token=2 type=room parent=0 label=Room_2 center=(9.80,2.40) extent=(4.60,4.60) mean=-50.21 std=6.88 min=-58.85 max=-34.31 uncertainty_mean=7.82 uncertainty_max=10.07]',
    '[token=9 type=room parent=0 label=Room_9 center=(13.00,10.50) extent=(5.00,4.40) mean=-63.89 std=6.05 min=-75.56 max=-49.30 uncertainty_mean=1.78 uncertainty_max=4.47]'],
  both: ['[token=2 type=room parent=0 label=Room_2 center=(9.80,2.40) extent=(4.60,4.60) mean=-37.00 std=6.60 min=-49.90 max=-26.72 uncertainty_mean=1.14 uncertainty_max=2.62]',
    '[token=9 type=room parent=0 label=Room_9 center=(13.00,10.50) extent=(5.00,4.40) mean=-63.71 std=4.32 min=-71.30 max=-55.13 uncertainty_mean=1.20 uncertainty_max=2.85]'],
};
export const EXPLORE_EXAMPLES_HEADER = 'EXAMPLES (from a different home; use its format, never its rooms or values; FACTUAL_MEMORY is shortened to the rooms asked about):';
export const EXPLORE_DEMONSTRATIONS = [
  [EX_Q, EX_TOK.start, '{"action":"navigate","region_id":"Room_9"}'],
  [EX_Q, EX_TOK.room9, '{"action":"navigate","region_id":"Room_2"}'],
  [EX_Q, EX_TOK.both, '{"action":"answer","answer":"Room_2 is stronger, averaging -37.00 dBm against -63.71 dBm in Room_9, a difference of 26.71 dB."}'],
  ['Which room is the access point in?', null,
    '{"action":"answer","answer":"The access point is in Room_4 (living room), near (1.60, 5.57) m, where the posterior mean peaks at -26.40 dBm."}'],
].map(([question, memory, action]) => ({
  question, action,
  render: () => [`QUESTION: ${question}`, ...(memory ? ['FACTUAL_MEMORY:', ...memory] : []), `ACTION: ${action}`].join('\n'),
}));

/** Demonstrations and header of a named set: 'paper' (release code), 'site' (held-out home), 'explore'. */
export function demonstrationSet(name = 'paper', n = 5) {
  if (name === 'explore') return { demonstrations: EXPLORE_DEMONSTRATIONS.slice(0, n), examplesHeader: EXPLORE_EXAMPLES_HEADER };
  if (name === 'site') return { demonstrations: SITE_DEMONSTRATIONS.slice(0, n), examplesHeader: SITE_EXAMPLES_HEADER };
  return { demonstrations: DEFAULT_DEMONSTRATIONS.slice(0, n) };
}

/** ROBOT_STATE line, as data_plane.RobotState.describe(). */
export function describeRobot({ x, y, theta = 0, remaining, measurements, travelled }) {
  return `pose=(${x.toFixed(2)}, ${y.toFixed(2)}, ${theta.toFixed(2)} rad) remaining_steps=${remaining} `
    + `measurements=${measurements} travelled=${travelled.toFixed(1)} m`;
}

/**
 * Scene graph JSON as scene_graph.SceneGraph.to_json() (compact separators). With a Perception (FLaME-Sim, the
 * robot builds the graph as it explores): every region of the floor plan is listed, those the robot has not seen
 * yet as provisional "unexplored" regions without their room type, and only the objects it has seen.
 */
export function sceneGraphJSON(world, { observedRooms = null, maxObjects = 40, perception = null } = {}) {
  const r2 = (v) => Math.round(v * 100) / 100;
  const rooms = world.rooms.filter((r) => !observedRooms || observedRooms.has(r.id));
  const nodes = rooms.map((r) => {
    const [x0, y0, x1, y1] = r.bbox;
    const seen = !perception || perception.hasRoom(r.id);
    return { id: r.id, type: 'region', label: !seen ? `${r.id} (unexplored)` : r.name ? `${r.id} (${r.name})` : r.id, centroid: [r2(r.centroid[0]), r2(r.centroid[1])], extent: [r2(x1 - x0), r2(y1 - y0)],
      observations: perception ? perception.observations(`room:${r.id}`) : 1, provisional: !seen };
  });
  const ids = new Set(rooms.map((r) => r.id));
  const objs = world.objects.filter((o) => (!o.room || ids.has(o.room)) && (!perception || perception.hasObject(o.id))).slice(0, maxObjects);
  for (const o of objs) {
    const [x0, y0, x1, y1] = o.rect;
    nodes.push({ id: o.id, type: 'object', label: o.label, centroid: [r2((x0 + x1) / 2), r2((y0 + y1) / 2)], extent: [r2(x1 - x0), r2(y1 - y0)],
      observations: perception ? perception.observations(`object:${o.id}`) : 3, provisional: false });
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

export const TOOL_NAMES = ['room_stats', 'rank_rooms', 'coverage', 'locate_source', 'fit_path_loss', 'counterfactual', 'explain', 'scene'];

/**
 * JSON Schema of one action, for constrained decoding (WebLLM's XGrammar, or an endpoint's json_schema mode):
 * navigate to one of the valid regions, answer with text, or (tool agent) call one of the belief tools or go
 * to a region, an object or the estimated router (goTo = the allowed targets).
 * The model can then only emit an action the parser accepts, so no turn is lost to a malformed reply or an
 * unknown region. WebLLM needs it as a JSON string (`JSON.stringify`), not an object.
 */
export function actionSchema(valid, { tools = null, answer = true, navigate = true, goTo = null } = {}) {
  const obj = (props) => ({ type: 'object', properties: props, required: Object.keys(props), additionalProperties: false });
  const any = [];
  if (navigate) any.push(obj({ action: { const: 'navigate' }, region_id: { type: 'string', enum: [...valid] } }));
  if (navigate && goTo?.length) any.push(obj({ action: { const: 'go_to' }, target: { type: 'string', enum: [...goTo] } }));
  if (answer) any.push(obj({ action: { const: 'answer' }, answer: { type: 'string' } }));
  if (tools?.length) any.push(obj({ action: { const: 'tool' }, name: { type: 'string', enum: [...tools] }, args: { type: 'object', additionalProperties: true } }));
  if (!any.length) throw new Error('actionSchema: no action left');
  return any.length === 1 ? any[0] : { anyOf: any };
}

/**
 * Note added to the question while the robot has no readings at all and the episode runs with
 * measureFirst (src/engine/agent.js): the model must then pick a region to measure before it may answer.
 */
export const MEASURE_FIRST_NOTE = '(No measurements have been taken yet. Navigate to the region whose readings matter most for this question before you answer.)';

/**
 * Note added to the question in the paper's fixed-evidence setting (runEpisode with navigate: false): the
 * robot does not move, and the model answers from the readings it is given. The site asks about our lab
 * this way, so every number the model sees comes from readings the robot took there.
 */
export const FIXED_EVIDENCE_NOTE = '(The robot cannot move in this setting. Answer now from the current evidence.)';

/**
 * Note added to the question with runEpisode's dbmNote option. In the 2026-12-17 evaluation the base Qwen2.5
 * models read the memory's dBm values correctly but compared them the wrong way round (-61 dBm called stronger
 * than -55 dBm, or meeting a -55 dBm requirement), which failed most room comparisons, video-call choices and
 * predicted changes. The note states the order once. It is general unit knowledge, not a hint about any answer.
 */
export const DBM_NOTE = '(Signal values are in dBm and are negative. The value closer to zero is the stronger signal. For example, -55 dBm is stronger than -61 dBm, a room at -61 dBm does not meet a -55 dBm requirement, and a change from -61 dBm to -55 dBm is a 6 dB gain.)';

// the scene tool when the whole scene graph is known (our lab; FLaME-Sim up to data v5), and when the robot builds it
// as it explores (FLaME-Sim, src/engine/perception.js)
const SCENE_TOOL_FULL = 'scene {"room","object"}: the scene graph and where the robot is. No arguments: the robot\'s region and its objects, '
  + 'and every region with its object count. room: that region\'s objects, doors, area and distance from the robot. '
  + 'object: every object with that label, its region, id and distance from the robot.\n';
const SCENE_TOOL_EXPLORE = 'scene {"room","object","all"}: the scene graph as the robot has seen it, and where the robot is. No arguments: the '
  + 'robot\'s region and its objects, and every region with its object count. room: that region\'s objects, doors, area '
  + 'and distance from the robot. object: every object seen with that label, its region, id and distance from the robot. '
  + 'all: true when the answer needs every region (a count or a list for the whole home). Regions the robot has not been '
  + 'inside are unexplored: their contents are unknown until it navigates there.\n';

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
  + SCENE_TOOL_FULL
  + 'Go to: when the question asks the robot to go somewhere, drive there and stop. Go to is not Navigate: it does not '
  + 'sense the region, and readings are only taken along the route. The target is a region id, an object id from the '
  + 'scene graph or a scene result, or "router" for the estimated source position. Its outcome is listed in TOOL_RESULTS.\n'
  + '{"action":"go_to","target":"<region id, object id, or router>"}\n'
  + 'Evidence: "insufficient" means navigate to the result\'s next_region; "sufficient" or "limited" (the sensing '
  + 'budget for this answer is spent) means answer now from the latest result. Always answer when no steps remain.'
);

export const AGENT_SYSTEM_PROMPT = `${SYSTEM_PROMPT}\n${TOOL_SPEC}`;
/** The agent's system prompt while the robot builds the scene graph as it explores. */
export const AGENT_SYSTEM_PROMPT_EXPLORE = AGENT_SYSTEM_PROMPT.replace(SCENE_TOOL_FULL, SCENE_TOOL_EXPLORE);

/**
 * Header of the worked examples a model that was not fine-tuned gets in the agent prompt (src/engine/demos.js picks
 * them from expert runs in FLaME-Sim training homes, by the question's wording). The fine-tuned model gets none.
 */
export const AGENT_EXAMPLES_HEADER = 'EXAMPLES (questions like this one, solved in other homes; follow how they use the actions, never their rooms or values):';

/** Prompt configuration of the fine-tuned agent (short: compact descriptors, small cap, no demonstrations). */
export const AGENT_PROMPT_CONFIG = { fmt: 'compact', cap: 24, maxObjects: 12, toolCap: 4 };

/**
 * Agent prompt = buildPrompt() + TOOL_RESULTS (one line per distinct tool call, latest result).
 * Returns { system, user, text } like buildPrompt.
 */
export function buildAgentPrompt({ question, robotState, validRegions, sceneGraph, factual, counterfactual = [], toolResults = [],
  toolCalls = 0, toolCap = AGENT_PROMPT_CONFIG.toolCap, demonstrations = [], examplesHeader = AGENT_EXAMPLES_HEADER, explore = false }) {
  const p = buildPrompt({ question, robotState, validRegions, sceneGraph, factual, counterfactual, demonstrations, examplesHeader });
  const head = p.user.replace(/\nACTION:$/, '');
  const tr = [`TOOL_RESULTS (calls used ${toolCalls}/${toolCap}):`, ...(toolResults.length ? toolResults : ['none'])];
  const user = `${head}\n${tr.join('\n')}\nACTION:`;
  const system = explore ? AGENT_SYSTEM_PROMPT_EXPLORE : AGENT_SYSTEM_PROMPT;
  return { system, user, text: [system, '', user].join('\n') };
}
