// Single source of truth for paper content. All numbers and the abstract are copied verbatim
// from the AAAI-27 PDF (main + supplement). The short texts (TLDR, challenges, pipeline,
// token types) are plain-English summaries of the paper written for the site.
// Nothing here is computed by the site.

export const ABSTRACT = 'AI Foundation models have significantly improved spatial reasoning over qualitative and quantitative relationships among physical objects, but many applications in robotics and sensing require reasoning about continuous spatial processes, such as temperature, gas, and radio propagation. These processes vary across space, are only partially observed through sparse measurements, and are shaped by physical structure and objects. To address this problem, we propose FLaME, which constructs a hierarchical spatial memory by combining scene context with spatial beliefs. By coupling this memory with Large Language Models (LLMs), FLaME guides embodied decision-making and answers queries about partially observed spatial processes. To reason beyond current observations, FLaME couples this memory with a counterfactual model that predicts how the field changes under structured interventions. We also introduce FLaME-Sim, a simulator that generates diverse scenarios with ground-truth spatial fields and environment-specific Q&A pairs, and provides an embodied robotic interface for active sensing and perception measurements, reconstructing scene and spatial fields. We evaluate FLaME on both simulated and real-world experiments across 7 reasoning categories. FLaME improves the overall reasoning score by 19.9 percentage points over the strongest baseline, demonstrating that grounding language in spatial memory enables embodied agents to sense, reason, and intervene in spatial processes and environment observations.';

export const TLDR = 'FLaME grounds a language model in a hierarchical spatial memory built from a scene graph and a Gaussian-process belief. The agent decides where to measure, answers questions about continuous fields such as WiFi, and predicts how interventions change them.';

export const HEADLINES = [
  { value: 19.9, unit: 'pp', label: 'overall reasoning score over the strongest baseline', src: 'Abstract' },
  { value: 45.9, unit: 'pp', label: 'gain on counterfactual questions over the strongest fine-tuned baseline', src: 'Main §Evaluation' },
  { value: 39, unit: '%', label: 'fewer measurements than greedy information gathering', src: 'Main §Sensing decisions' },
  { value: 42, unit: '%', label: 'less travel distance for the same budget', src: 'Main §Sensing decisions' },
  { value: 57.6, unit: '%', label: 'relative gain in our laboratory (45.1 → 71.1)', src: 'Main §Real-world' },
  { value: 118, unit: 'tokens', label: 'compress 32,768 GP posterior values', src: 'Main §Evaluation' },
];

export const CHALLENGES = [
  { k: 'Defined over space', v: 'A field is defined over space. The representation must combine the field with its environment.' },
  { k: 'Observed at sparse points', v: 'A deterministic map is not enough. The agent needs a calibrated probabilistic belief and must decide where to measure next.' },
  { k: 'Shaped by geometry', v: 'Walls and objects determine how the field behaves. "What if" questions require a model of how interventions change the field, not correlations.' },
];

export const PIPELINE = [
  { id: 'plane', title: 'Data plane', sub: 'P_t = (G_t, μ_t, σ²_t)', text: 'A scene graph from 3-D perception (ConceptGraphs) and a Gaussian-process mean and variance of the field, in one world frame.' },
  { id: 'memory', title: 'Hierarchical spatial memory', sub: 'M_t = {m_k}', text: 'A graph-attention scene encoder and a convolutional field encoder, fused by cross-attention into six token types: global, room, patch, boundary, object and epistemic.' },
  { id: 'cf', title: 'Counterfactual model', sub: 'M^cf = M^patch + Φθ(M^patch, z_cf, ê)', text: 'An intervention encoder converts a "what if" question into a structured edit (20 classes). A transformer transition network predicts residual counterfactual patch tokens.' },
  { id: 'llm', title: 'Grounded LLM', sub: 'A ∈ {Navigate(r), Answer(â)}', text: 'A memory adapter projects typed tokens into the LLM. The LLM either answers or selects a question-relevant region to sense.' },
  { id: 'robot', title: 'Embodied loop', sub: 'A* + greedy IG inside the region', text: 'A deterministic planner drives to the region and collects WiFi measurements and RGB-D observations. The GP, the scene graph and the memory are then updated.' },
];

export const TOKEN_TYPES = [
  { kind: 'global', label: 'Global', text: 'The whole map. A stable reference for any question.' },
  { kind: 'room', label: 'Room', text: 'One per room. The unit the policy acts on.' },
  { kind: 'patch', label: 'Patch', text: 'Squares of about 1.5 m inside each room. Local field variation.' },
  { kind: 'boundary', label: 'Boundary', text: 'A 0.35 m band around walls and doors, where the field changes sharply.' },
  { kind: 'object', label: 'Object', text: 'Footprints of persistent objects (> 0.15 m²). Field changes linked to objects.' },
  { kind: 'epistemic', label: 'Epistemic', text: 'Parts of a room above its 80th-percentile posterior variance. Where the agent is uncertain.' },
];

export const CATEGORY_TEXT = {
  Descriptive: 'Factual questions about the current belief.',
  Spatial: 'Relative and directional comparisons.',
  Quantitative: 'Numerical values, areas and thresholds.',
  Uncertainty: 'Evidence sufficiency and calibration.',
  Explanatory: 'Causal attribution: distance vs. structure.',
  Physics: 'Propagation-physics reasoning and feasibility.',
  Counterfactual: 'Predictions under hypothetical interventions.',
};

// ---------------------------------------------------------------- Table 1 ----
export const TABLE1_COLUMNS = ['Overall', 'Numerical', 'Embodied', 'Descriptive', 'Spatial', 'Quantitative', 'Uncertainty', 'Explanatory', 'Physics', 'Counterfactual'];
const row = (method, group, family, vals) => ({ method, group, family, values: Object.fromEntries(TABLE1_COLUMNS.map((c, i) => [c, vals[i]])) });
// [mean, std] pairs; null = not applicable
export const TABLE1 = [
  row('GPT-5.5 + FP', 'sim', 'proprietary', [[41.1, 2.8], [44.3, 3.3], [30.4, 4.2], [55.9, 3.0], [44.6, 3.1], [42.7, 3.3], [38.5, 4.0], [34.6, 4.0], [39.4, 3.6], [32.0, 5.0]]),
  row('Opus 4.6 + FP', 'sim', 'proprietary', [[40.6, 3.2], [42.8, 3.7], [31.8, 4.5], [55.5, 3.1], [44.5, 3.2], [42.8, 3.8], [38.6, 4.2], [35.0, 4.0], [39.7, 3.8], [28.1, 4.7]]),
  row('FT Qwen 7B + FP', 'sim', 'finetuned', [[49.8, 2.7], [51.6, 3.0], [42.3, 3.4], [58.6, 2.3], [60.5, 2.6], [56.6, 3.1], [52.9, 3.5], [48.7, 3.7], [52.1, 3.3], [19.2, 4.1]]),
  row('FT Llama 70B + FP', 'sim', 'finetuned', [[51.7, 2.3], [52.4, 2.6], [40.8, 3.0], [60.9, 1.9], [66.2, 2.2], [57.4, 2.7], [57.0, 3.1], [50.2, 3.3], [51.5, 2.9], [18.7, 3.8]]),
  row('FT Qwen 7B + PT', 'sim', 'finetuned', [[55.8, 2.2], [55.8, 3.1], [58.8, 3.2], [61.8, 2.5], [67.7, 3.0], [63.0, 2.7], [61.8, 3.8], [55.5, 4.1], [60.4, 3.0], [20.4, 3.9]]),
  row('FT Llama 70B + PT', 'sim', 'finetuned', [[55.3, 2.5], [57.3, 3.1], [49.3, 2.8], [67.5, 2.1], [67.2, 2.7], [58.4, 3.1], [60.4, 2.6], [51.7, 3.1], [53.6, 2.4], [28.3, 3.4]]),
  row('FLaME + Qwen 7B', 'sim', 'flame', [[72.9, 1.9], [68.3, 2.5], [60.5, 2.8], [60.7, 1.5], [88.0, 2.0], [80.5, 2.5], [78.9, 2.9], [66.4, 3.0], [70.4, 2.3], [65.4, 3.7]]),
  row('FLaME + Llama 70B', 'sim', 'flame', [[75.7, 1.3], [78.9, 1.6], [65.9, 1.8], [72.8, 0.9], [85.3, 0.9], [80.2, 1.3], [78.5, 1.7], [67.4, 2.0], [71.5, 1.4], [74.2, 2.5]]),
  row('FT Llama 70B + PT', 'fixed', 'finetuned', [[40.3, 3.2], [41.0, 3.2], null, [43.0, 3.0], [48.9, 3.2], [44.5, 3.6], [41.4, 3.8], [40.0, 3.3], [46.6, 3.6], [7.7, 4.5]]),
  row('FLaME + Llama 70B', 'fixed', 'flame', [[62.6, 1.2], [66.2, 1.4], null, [64.9, 0.8], [68.5, 1.1], [64.9, 1.4], [57.4, 1.7], [61.0, 2.4], [61.3, 1.7], [60.2, 2.5]]),
  row('FT Llama 70B + PT', 'real', 'finetuned', [[45.1, 1.1], [41.2, 1.2], [37.8, 5.0], [49.9, 3.9], [53.3, 2.2], [45.0, 1.1], [41.6, 2.7], [42.1, 2.1], [49.1, 2.9], [11.7, 7.8]]),
  row('FLaME + Llama 70B', 'real', 'flame', [[71.1, 1.1], [76.2, 1.4], [69.1, 1.3], [76.1, 2.1], [74.8, 1.1], [70.9, 1.2], [80.1, 1.2], [67.7, 1.0], [63.8, 1.4], [64.3, 1.5]]),
];
export const TABLE1_GROUPS = {
  sim: 'Embodied evaluation in FLaME-Sim',
  fixed: 'Fixed-evidence comparison in FLaME-Sim (no navigation)',
  real: 'Real-world embodied evaluation (laboratory, TurtleBot2e)',
};
export const TABLE1_NOTE = 'With FP, a baseline reads the GP posterior maps as flattened numbers. With PT, the maps are split into uniform patches, one token each. FT marks a fine-tuned model. A blinded LLM judge scores every answer from 0 to 10, shown here ×10, and its scores have a Spearman correlation of 0.81 with a human annotator. Values are the mean ± standard deviation over five trials.';

// ------------------------------------------------------- supplement figures ----
export const DECOMPOSITION = [ // supplement Fig. 4 — matched Llama-70B, 118-token budget
  { label: 'Patches, 54 tokens', value: 55.3, kind: 'baseline' },
  { label: 'Patches, 118 tokens', value: 55.6, kind: 'baseline' },
  { label: 'Flat learned', value: 66.4, kind: 'fusion' },
  { label: 'Unordered multiscale', value: 69.3, kind: 'fusion' },
  { label: 'Full hierarchical', value: 75.7, kind: 'flame' },
];

export const TOKEN_ABLATION = [ // supplement Table 12 (overall)
  { variant: 'All six types', tokens: 118, overall: 75.7, uncertainty: 78.5, counterfactual: 74.2, spatial: 85.3 },
  { variant: '− patch', tokens: 118, overall: 70.4, uncertainty: 74.5, counterfactual: 57.3, spatial: 81.4 },
  { variant: '− room', tokens: 118, overall: 71.3, uncertainty: 73.1, counterfactual: 71.0, spatial: 80.6 },
  { variant: '− epistemic', tokens: 118, overall: 72.6, uncertainty: 68.4, counterfactual: 72.1, spatial: 84.4 },
  { variant: '− boundary', tokens: 118, overall: 73.1, uncertainty: 76.9, counterfactual: 69.8, spatial: 78.9 },
  { variant: '− object', tokens: 118, overall: 74.0, uncertainty: 77.8, counterfactual: 70.6, spatial: 83.1 },
  { variant: 'Global + room only', tokens: 12, overall: 62.1, uncertainty: 58.7, counterfactual: 48.5, spatial: 71.4 },
];

export const CAPACITY = [ // supplement Table 9
  { setting: 'Patch tokens', max: 54, realized: 54, rmse: 2.10, overall: 55.3 },
  { setting: 'Patch tokens', max: 118, realized: 118, rmse: 2.04, overall: 55.6 },
  { setting: 'Patch tokens', max: 236, realized: 236, rmse: 1.98, overall: 54.9 },
  { setting: 'FLaME', max: 40, realized: 39, rmse: 1.83, overall: 68.4 },
  { setting: 'FLaME', max: 80, realized: 76, rmse: 1.54, overall: 73.1 },
  { setting: 'FLaME', max: 160, realized: 118, rmse: 1.41, overall: 75.7 },
  { setting: 'FLaME', max: 236, realized: 121, rmse: 1.39, overall: 75.9 },
];

export const CF_VS_RESIM = [ // supplement Table 14
  { variant: 'FLaME transition network', simRmse: 2.22, simScore: 74.2, realRmse: 2.35, realScore: 64.3, latency: 31, materials: false, rerender: false, kind: 'flame' },
  { variant: 'Re-simulation, true geometry and materials', simRmse: 1.88, simScore: 77.9, realRmse: 2.04, realScore: 70.1, latency: 640, materials: true, rerender: true, kind: 'oracle' },
  { variant: 'Re-simulation, estimated graph, true materials', simRmse: 2.61, simScore: 69.8, realRmse: 3.12, realScore: 59.4, latency: 655, materials: true, rerender: true, kind: 'resim' },
  { variant: 'Re-simulation, estimated graph, default materials', simRmse: 3.04, simScore: 62.1, realRmse: 3.87, realScore: 54.6, latency: 648, materials: false, rerender: true, kind: 'resim' },
  { variant: 'Transition network on uniform patches', simRmse: 3.26, simScore: 51.3, realRmse: 4.11, realScore: 43.8, latency: 29, materials: false, rerender: false, kind: 'baseline' },
  { variant: 'No counterfactual model', simRmse: null, simScore: 32.3, realRmse: null, realScore: 24.6, latency: 0, materials: false, rerender: false, kind: 'baseline' },
];

export const INTERVENTION_ENCODER = [ // supplement Table 15
  { method: 'FLaME intervention encoder', acc: 88.6, nmae: 0.071, invalid: 0.0, latency: 8 },
  { method: 'Llama 70B, class only', acc: 93.4, nmae: null, invalid: 1.4, latency: 1240 },
  { method: 'Llama 70B, structured output', acc: 91.8, nmae: 0.118, invalid: 5.9, latency: 1610 },
  { method: 'Qwen 7B, structured output', acc: 79.4, nmae: 0.207, invalid: 12.3, latency: 265 },
];
export const INTERVENTION_GROUPS = [{ g: 'Parametric', acc: 91.2 }, { g: 'Geometric', acc: 86.4 }, { g: 'Topological', acc: 87.1 }, { g: 'Null', acc: 96.8 }];

export const LAMBDA_SWEEP = [ // supplement Fig. 5 / Table 16
  { lambda: 0, overall: 73.9, embodied: 54.2, steps: 7.6, meas: 68 },
  { lambda: 0.25, overall: 75.0, embodied: 62.8, steps: 4.9, meas: 50 },
  { lambda: 0.5, overall: 75.7, embodied: 65.9, steps: 4.1, meas: 43 },
  { lambda: 1.0, overall: 74.4, embodied: 66.3, steps: 3.4, meas: 37 },
  { lambda: 2.0, overall: 70.1, embodied: 64.0, steps: 2.6, meas: 29 },
];

export const SENSING_POLICIES = [ // supplement Table 17
  { policy: 'Random region', overall: 54.8, e025: 46.1, e05: 42.0, e1: 35.4, meas: 74, dist: 41.6 },
  { policy: 'Greedy, whole floor', overall: 62.3, e025: 56.4, e05: 51.5, e1: 43.7, meas: 71, dist: 38.4 },
  { policy: 'Greedy, rooms in the question', overall: 68.7, e025: 63.4, e05: 58.8, e1: 52.4, meas: 52, dist: 27.9 },
  { policy: 'FLaME, learned selection', overall: 75.7, e025: 70.4, e05: 65.9, e1: 60.5, meas: 43, dist: 22.3, flame: true },
  { policy: 'Oracle relevance set', overall: 78.4, e025: 74.1, e05: 69.2, e1: 63.8, meas: 38, dist: 19.8, oracle: true },
];

export const DENSITY = [ // supplement Table 18 / Fig. 6
  { bin: '[20, 50]', flame: 68.9, pt: 44.2 },
  { bin: '(50, 100]', flame: 73.4, pt: 51.8 },
  { bin: '(100, 200]', flame: 77.8, pt: 58.9 },
  { bin: '(200, 300]', flame: 81.2, pt: 64.6 },
];
export const BACKBONES = [
  { name: 'Llama 8B', flame: 70.3, pt: 52.4 },
  { name: 'Qwen 7B', flame: 72.9, pt: 55.8 },
  { name: 'Qwen 32B', flame: 74.5, pt: 57.1 },
  { name: 'Llama 70B', flame: 75.7, pt: 55.3 },
];

export const CONTEXT = [ // supplement Table 21 / Fig. 7
  { rep: 'Flattened posterior (FP)', tokens: 13480, overall: 51.7 },
  { rep: 'Patch tokens (PT)', tokens: 1986, overall: 55.3 },
  { rep: 'FLaME, minimal descriptor', tokens: 2680, overall: 71.2 },
  { rep: 'FLaME, compact descriptor', tokens: 4686, overall: 74.8 },
  { rep: 'FLaME, full descriptor', tokens: 7990, overall: 75.7 },
];

export const REAL_SCALING = { baseline: [50.3, 39.2], flame: [72.4, 69.3], rooms: [4, 8] };

export const MEMORY_RMSE = [ // main §Spatial memory
  { label: 'FLaME hierarchical memory', rmse: 1.41 },
  { label: 'Unordered memory', rmse: 1.89 },
  { label: 'Uniform patch tokens', rmse: 2.10 },
];

export const FAILURES = [ // supplement §Limitations
  { k: 'Premature answering', v: 24 }, { k: 'Scene-graph errors', v: 22 }, { k: 'GP misspecification', v: 18 },
  { k: 'Region selection', v: 14 }, { k: 'Intervention parsing', v: 11 }, { k: 'Numeric formatting', v: 11 },
];

export const SIM_FACTS = [
  { k: '112,214', v: 'structural configurations before continuous parameters' },
  { k: '450', v: 'human-written Q&A templates × 5 paraphrases' },
  { k: '7', v: 'reasoning categories' },
  { k: '20', v: 'parametric, geometric and topological interventions' },
  { k: '4,000 / 1,500', v: 'train / test scenes (disjoint floorplans)' },
  { k: '3', v: 'complexity levels: 64 m² with 1 source to 215 m² with 3 sources' },
];

export const REAL_FACTS = [
  { k: '22 m × 11 m', v: 'laboratory, 9 rooms, 3 WiFi sources' },
  { k: 'TurtleBot2e', v: 'RGB-D + RSSI; RTAB-Map, SAM 3, ConceptGraphs' },
  { k: '0 / 50 / 150', v: 'initial samples: empty, under- and well-sampled' },
  { k: '1.51 ± 0.2 dB', v: 'memory RMSE in our laboratory' },
  { k: '2.35 ± 0.25 dB', v: 'counterfactual RMSE across 5 enacted interventions' },
  { k: '180', v: 'closed-loop executed episodes per system' },
];

// ---------------------------------------------------------- Fig. 4 (main) ----
export const FIG4 = [
  { cat: 'Descriptive', q: 'Which room is the WiFi access point in?', base: 'The access point is in Room 1.', flame: 'Source is in Room 1 near table at (4.2, 8.1 m).' },
  { cat: 'Descriptive', q: 'Where does signal change most sharply?', base: 'Signal gradually weakens away from router.', flame: 'Sharpest drop occurs near wall connecting Room 1 and Room 6.' },
  { cat: 'Spatial', q: 'I want to attend a video call, which needs at least −55 dBm. Which room is better among Room 3, Room 4, Room 5 and Room 6?', base: 'I can’t confirm source location yet. Let me navigate to Room 1 to find source.', baseActions: ['Navigate(Room1)'], baseFinal: 'Room 6 is closest to the router.', flame: 'Source is at (4.2, 8.1) m. Room 3 is not measured and has a lot of uncertainty. Let me take a reading there.', flameActions: ['Navigate(Room3)'], flameFinal: 'No room is reliable but Room 3 is best of the three, but Room 1 is safe for call.' },
  { cat: 'Quantitative', q: 'How much area is suitable for high-speed workstations?', base: 'Most of the floor should provide a usable connection.', flame: 'Only 32% of area is suitable for workstations, with signal above −50 dBm.' },
  { cat: 'Explanatory', q: 'Why does signal drop in Room 5? Is it because of walls?', base: 'The signal drops because many walls and objects block Room 5.', flame: 'Distance causes 80% of the loss, and the walls and objects add 20% of the loss.' },
  { cat: 'Counterfactual', q: 'If we move the source to the corridor between Room 3 and Room 6 in Room 1, what does the field become at Room 5?', base: 'It would get better, since the router would be closer to that room.', flame: 'Seems like Room 1 is not exploited to interpret the source characteristics. Let me collect more measurements in Room 1.', flameActions: ['Navigate(Room1)'], flameFinal: 'Room 5 improves from −62 dBm to −44 dBm, an 18 dB gain, because the new source location provides a much shorter and less obstructed signal path.' },
  { cat: 'Physics', q: 'How low must the path-loss exponent be to achieve greater than 90% coverage for high-end workstations (minimum −50 dBm)?', base: 'Lowering the exponent to 2 can make the coverage hit 90%.', flame: '90% coverage would require an impossible n = 1.45; adding four APs realistically raises coverage from 31% to 95%.' },
];
export const FIG4_NOTE = 'Representative real-world answers of FLaME and the fine-tuned Llama 70B + PT baseline in the undersampled scenario (t = 50, 6 rooms), as reported in the paper (Fig. 4).';

