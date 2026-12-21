// ---------------------------------------------------------------------------
// EDIT ME: the paper and arXiv links are placeholders until the camera-ready is public.
// ---------------------------------------------------------------------------
export const SITE = {
  title: 'FLaME',
  fullTitle: 'FLaME: Grounding Large Language Models for Embodied Reasoning of Spatial Processes',
  venue: 'AAAI 2027 Main Track',
  authors: [
    { name: 'Sai Krishna Ghanta', url: '', affil: [1] },
    { name: 'Ramviyas Parasuraman', url: '', affil: [1] },
  ],
  affiliations: ['School of Computing, University of Georgia'],
  // the lab's logo under the authors, linking to the lab's site
  lab: { name: 'Heterogeneous Robotics Lab (HeRoLab), University of Georgia', url: 'https://hero.uga.edu/', logo: 'img/herolab.png', w: 390, h: 129 },
  // A link without an address is shown in place, marked "soon" (paper and arXiv until they are public).
  links: {
    paper: null,         // PDF / proceedings
    arxiv: null,
    code: 'https://github.com/herolab-uga/FLAME',
    video: '#real',      // the real-world experiment videos on this page
  },
  bibtex: `@inproceedings{ghanta2027flame,
  title     = {FLaME: Grounding Large Language Models for Embodied Reasoning of Spatial Processes},
  author    = {Ghanta, Sai Krishna and Parasuraman, Ramviyas},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}`,
  // Optional: an OpenAI-compatible endpoint hosting a model fine-tuned with FLaME (e.g. vLLM).
  // When set, the demo's "Your endpoint" backend starts with it.
  defaultEndpoint: { url: '', model: '' },
  // Hosted language model for the demo, so visitors need no download and no key.
  // `hosted.url`: an OpenAI-compatible endpoint the project runs, for example the Cloudflare
  // Worker in tools/llm-proxy (Qwen on Workers AI, free daily allowance). When set, it is the
  // default model. Without it, the demo defaults to Qwen through Puter (each visitor's free
  // guest account) and still offers Qwen in the browser (WebLLM) and a custom endpoint.
  // `flame`: our fine-tuned models' MLC builds on Hugging Face (tools/sft, sft_mlc.sbatch), first = default. The
  // in-browser picker offers them first and runs them in the tool loop they were trained in. An entry without a url
  // is hidden. The 3B scored as well as the 7B (tools/_work/sft_eval_v5.md) at a third of the download and needs less
  // GPU memory, so it leads.
  llm: { hosted: { url: '', model: '@cf/qwen/qwen3-30b-a3b-fp8', label: 'Qwen3-30B-A3B' },
    flame: [
      { url: 'https://huggingface.co/Krishna311002/FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 3B fine-tuned on FLaME-Sim', size: '1.5 GB' },
      { url: 'https://huggingface.co/Krishna311002/FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 7B fine-tuned on FLaME-Sim', size: '4.3 GB' },
    ] },
  // FLaME-Sim scenes in the playground: 'explore', the robot builds the scene graph from what its camera sees as it
  // explores (as in the paper's simulator); 'full', the whole graph from the start. Keep 'full' while the fine-tuned
  // model is v5: it was trained with the full graph. Switch to 'explore' with a model trained on FLAME_GRAPH=explore.
  simGraph: 'full',
  // Usage tracking for the public site. Off by default. To enable, set an endpoint that accepts
  // JSON beacons (see src/shared/track.js). The claude.ai development preview tracks usage
  // through the artifact database instead and ignores this setting.
  analytics: { endpoint: null },
};
