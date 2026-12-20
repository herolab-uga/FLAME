// One embodied episode: a world (its true field), the agent's belief, the robot,
// and the interaction log. Pure logic — hosted inside the Web Worker for the pages and
// used directly by the Node tests.
import { rng } from './core.js';
import { Belief } from './belief.js';
import { describeMemory, typeCounts, buildSupports } from './memory.js';
import { buildPrompt, describeRobot, sceneGraphJSON, DEFAULT_DEMONSTRATIONS } from './prompt.js';
import { executeNavigate, executeGoTo, robotStart, regionInformationGain } from './sensing.js';
import { applyIntervention } from './interventions.js';
import { questionsFor, beliefOnFine, PROPAGATION_PRIOR } from './programs.js';
import { Perception } from './perception.js';

export const MAX_STEPS = 10;
export const PROMPT_CHARS_PER_TOKEN = 2.2;   // 2.28 to 2.64 measured on the site prompts (Qwen2.5 tokenizer)
// shortening steps for a prompt over its budget, mildest first. The furniture in the scene graph goes first:
// the prompts that overflow are the counterfactual ones, and their answers come from the two memories
const PROMPT_SHRINK = [
  (o) => ({ ...o, maxObjects: Math.min(o.maxObjects, 20) }),
  (o) => ({ ...o, maxObjects: Math.min(o.maxObjects, 10) }),
  (o) => ({ ...o, maxObjects: 0 }),
  (o) => ({ ...o, cfCap: Math.min(o.cfCap, 30) }),
  (o) => ({ ...o, cap: Math.min(o.cap, 24) }),
  (o) => ({ ...o, cfCap: Math.min(o.cfCap, 16) }),
  (o) => ({ ...o, demos: Math.min(o.demos, 3) }),
  (o) => ({ ...o, cap: Math.min(o.cap, 16) }),
  (o) => ({ ...o, cap: Math.min(o.cap, 10), cfCap: Math.min(o.cfCap, 10) }),
];

export class Session {
  /**
   * graph: 'explore' (FLaME-Sim): the robot starts with the floor plan only and builds the scene graph from what
   * its camera sees (src/engine/perception.js), as in the paper's simulator. 'full': the whole graph from the
   * start (our lab, whose graph comes from the real mapping run; and FLaME-Sim before this option existed).
   */
  constructor(world, { seed = 7, precollect = true, factor = 2, gp = {}, startAt = 'slam', graph = 'full' } = {}) {
    this.world = world;
    this.seed = seed;
    this.rand = rng(seed);
    this.belief = new Belief(world, { factor, gp });
    this.robot = robotStart(world, startAt);
    this.precollected = 0;
    if (precollect && world.precollection?.P?.length) {
      this.belief.add(world.precollection.P, world.precollection.y);
      this.precollected = world.precollection.P.length;
    }
    this.perception = graph === 'explore' && world.kind === 'sim' ? new Perception(world) : null;
    this.resetPerception();
    this.steps = 0;
    this.q0 = { steps: 0, travelled: 0 };   // where the current question started (beginQuestion)
    this.history = [];
    this._questions = null;
  }

  get validRegions() { return this.world.rooms.map((r) => r.id); }

  /**
   * Start the robot's scene graph again: what it saw where the readings it already holds were taken, and a look
   * around where it stands.
   */
  resetPerception() {
    if (!this.perception) return;
    this.perception = new Perception(this.world);
    if (this.precollected) this.lookAroundAt(this.world.precollection.P.slice(0, this.precollected));
    this.perception.lookAround(this.robot.x, this.robot.y, this.robot.theta ?? 0);
  }

  /** Put the robot somewhere else before the episode starts (a random start). */
  placeRobot(robot) { this.robot = robot; this.resetPerception(); }

  /** Look around at points at least 1.5 m apart (where earlier readings were taken). */
  lookAroundAt(points, spacing = 1.5) {
    const kept = [];
    for (const [x, y] of points) {
      if (kept.some(([u, v]) => Math.hypot(u - x, v - y) < spacing)) continue;
      kept.push([x, y]);
      this.perception.lookAround(x, y, 0);
    }
  }

  /** Camera updates along the routes of a navigate or go_to result; a navigation ends with a look around. */
  perceive(res, { look = false } = {}) {
    if (!this.perception) return;
    for (const seg of res.segments ?? []) this.perception.follow(seg.path);
    if (look) this.perception.lookAround(this.robot.x, this.robot.y, this.robot.theta ?? 0);
  }

  /** The scene graph the agent reads (prompt.js sceneGraphJSON). */
  sceneGraph(opts = {}) { return sceneGraphJSON(this.world, { ...opts, perception: this.perception }); }

  questions() {
    if (!this._questions) this._questions = questionsFor(this.world);
    return this._questions;
  }
  question(id) { return this.questions().find((q) => q.id === id); }

  /** Factual memory (typed descriptors). */
  memory({ fmt = 'full', cap = 160 } = {}) {
    const supports = this.belief.supports({ maxTokens: cap, seen: this.perception?.objects() ?? null });
    return { supports, lines: describeMemory(supports, 'factual', fmt), counts: typeCounts(supports) };
  }

  /** Predicted counterfactual raster: belief + re-simulated change under a generic propagation prior. */
  cfRaster(e) {
    const w = this.world, r = this.belief.raster(), g = r.grid;
    const prior = w.clone();
    if (prior.kind === 'lab') Object.assign(prior.phys, PROPAGATION_PRIOR);
    const cfw = applyIntervention(prior, e).world;
    const F0 = prior.truth({ samples: 48, grid: g, mask: r.valid }), F1 = cfw.truth({ samples: 48, grid: g, mask: r.valid });
    const mean = new Float32Array(g.n).fill(NaN);
    for (let k = 0; k < g.n; k++) if (r.valid[k]) mean[k] = r.mean[k] + (F1[k] - F0[k]);
    return { grid: g, mean, variance: r.variance, valid: r.valid };
  }

  /** Counterfactual memory: room + patch tokens of the predicted field, state=edited. */
  cfMemory(e, { fmt = 'full', cap = 60 } = {}) {
    const ras = this.cfRaster(e);
    const b = this.belief;
    const all = buildSupports(ras, { rooms: b.rooms, objects: [], occupancy: null }, { maxTokens: 400 });
    const keep = all.filter((s) => s.kind === 'room' || s.kind === 'patch').slice(0, cap);
    return { supports: keep, lines: describeMemory(keep, 'counterfactual', fmt), raster: ras };
  }

  /** A new question on the same session: its step limit and travel distance start again (the belief is kept). */
  beginQuestion() { this.q0 = { steps: this.steps, travelled: this.robot.travelled }; }
  get questionSteps() { return this.steps - this.q0.steps; }
  get questionTravelled() { return this.robot.travelled - this.q0.travelled; }

  robotState() {
    return describeRobot({ x: this.robot.x, y: this.robot.y, theta: this.robot.theta, remaining: MAX_STEPS - this.questionSteps,
      measurements: this.robot.measurements + this.precollected, travelled: this.questionTravelled });
  }

  /** Prompt for the current step. */
  /**
   * The paper prompt. budget (tokens, optional) is the most the model's context can take: the prompt is
   * shortened step by step until its estimated length fits (fewer scene-graph objects, then fewer
   * counterfactual and factual memory tokens, then fewer worked examples). The estimate counts
   * PROMPT_CHARS_PER_TOKEN characters per token, below the densest Qwen2.5 prompts measured (2.28).
   */
  prompt(questionText, { cf = null, fmt = 'full', cap = 160, cfCap = 60, maxObjects = 40, budget = null, demonstrations = DEFAULT_DEMONSTRATIONS, examplesHeader } = {}) {
    const build = (o) => {
      const mem = this.memory({ fmt, cap: o.cap });
      const cfm = cf ? this.cfMemory(cf, { fmt, cap: o.cfCap }) : null;
      const p = buildPrompt({
        question: questionText, robotState: this.robotState(), validRegions: this.validRegions,
        sceneGraph: this.sceneGraph({ maxObjects: o.maxObjects }), factual: mem.lines, counterfactual: cfm ? cfm.lines : [],
        demonstrations: demonstrations.slice(0, o.demos), ...(examplesHeader ? { examplesHeader } : {}),
      });
      return { ...p, memory: mem, cfMemory: cfm, fit: o };
    };
    let o = { cap, cfCap, maxObjects, demos: demonstrations.length };
    let p = build(o);
    if (!budget) return p;
    const tokens = (q) => Math.ceil((q.system.length + q.user.length) / PROMPT_CHARS_PER_TOKEN);
    for (const f of PROMPT_SHRINK) {
      if (tokens(p) <= budget) break;
      const next = f(o);
      if (Object.keys(next).every((k) => next[k] === o[k])) continue;
      o = next; p = build(o);
    }
    return p;
  }

  navigate(regionId, cfg) {
    this.steps += 1;
    const res = executeNavigate({ world: this.world, belief: this.belief, robot: this.robot, regionId, rand: this.rand, cfg });
    this.perceive(res, { look: true });
    this.history.push({ step: this.steps, action: 'navigate', region: regionId, ok: res.ok, distance: res.distance, measurements: res.measurements });
    return res;
  }

  /**
   * Drive to a goal point and stop (go_to; src/engine/tools.js agentGoTo resolves the target). A step like
   * navigate. `goal` null records a move that could not start (unknown target or no source estimate).
   */
  goTo(goal, { regionMask = null, fallback = false, target = null, reason = 'unknown target' } = {}, cfg) {
    this.steps += 1;
    const res = goal ? executeGoTo({ world: this.world, belief: this.belief, robot: this.robot, goal, regionMask, fallback, rand: this.rand, cfg })
      : { ok: false, reason, segments: [], distance: 0, measurements: 0, end: [this.robot.x, this.robot.y], gap: null };
    this.perceive(res);
    this.history.push({ step: this.steps, action: 'go_to', target, ok: res.ok, distance: res.distance, measurements: res.measurements });
    return res;
  }

  informationGain() { return regionInformationGain(this.world, this.belief); }

  /** Truth / grounded answer / grade for a question id. */
  truthOf(qid) { const q = this.question(qid); return q.truth(this.world, this.belief); }
  groundedAnswer(qid) { const q = this.question(qid); return q.grounded({ world: this.world, belief: this.belief }); }
  grade(qid, text) { const q = this.question(qid); const t = this.truthOf(qid); return { truth: t, ...q.grade(text, t, this.world) }; }

  /**
   * Deterministic stand-in policy (NO language model): question-restricted greedy
   * information gain until the relevant rooms are resolved, then the grounded answer.
   * Returns the reply as JSON text so it goes through the same parser as an LLM.
   */
  standinReply(qid, { sigmaStop = 2.5, minReadings = 6, maxNav = 3 } = {}) {
    const q = this.question(qid);
    const stats = this.belief.roomStats();
    const rel = q.relevant.length ? q.relevant : this.validRegions;
    const navs = this.history.filter((h) => h.action === 'navigate').length;
    // evidence is insufficient where a relevant room is barely sampled or still uncertain
    const thin = stats.filter((s) => rel.includes(s.id) && (s.readings < minReadings || s.sigma > sigmaStop));
    if (thin.length && navs < maxNav && this.steps < MAX_STEPS - 1) {
      const ig = this.informationGain();
      const target = thin.map((s) => s.id).sort((a, b) => (ig[b] ?? 0) - (ig[a] ?? 0))[0];
      return JSON.stringify({ action: 'navigate', region_id: target });
    }
    return JSON.stringify({ action: 'answer', answer: this.groundedAnswer(qid) });
  }

  /** Belief on the fine grid (for display at full resolution). */
  beliefFine() { return beliefOnFine(this.world, this.belief); }
}
