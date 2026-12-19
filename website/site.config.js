// ---------------------------------------------------------------------------
// EDIT ME: everything here is a placeholder until the camera-ready is public.
// The PDF is anonymised and the repo has no BibTeX, so authors, affiliations,
// links and the citation key are left for the owner to fill in.
// ---------------------------------------------------------------------------
export const SITE = {
  title: 'FLaME',
  fullTitle: 'FLaME: Grounding Large Language Models for Embodied Reasoning of Spatial Processes',
  venue: 'AAAI 2027 Main Track',
  authors: [
    // { name: 'First Author', url: '', affil: [1] },
    { name: 'Author One', url: '#', affil: [1], placeholder: true },
    { name: 'Author Two', url: '#', affil: [1], placeholder: true },
    { name: 'Author Three', url: '#', affil: [2], placeholder: true },
  ],
  affiliations: ['Affiliation 1', 'Affiliation 2'],
  // A link without an address is shown in place, marked "soon" (paper and arXiv until they are public).
  links: {
    paper: null,         // PDF / proceedings
    arxiv: null,
    code: 'https://github.com/herolab-uga/FLAME',
    video: '#real',      // the real-world experiment videos on this page
  },
  // Replace author = {Anonymous} with the camera-ready author list.
  bibtex: `@inproceedings{flame2027,
  title     = {FLaME: Grounding Large Language Models for Embodied Reasoning of Spatial Processes},
  author    = {Anonymous},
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
  // `flame.url`: the Hugging Face repository of our fine-tuned model's MLC build (tools/sft, sft_mlc.sbatch),
  // e.g. 'https://huggingface.co/<org>/FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC'. When set, the in-browser picker
  // offers it first and runs it in the tool loop it was trained in. Empty: hidden.
  llm: { hosted: { url: '', model: '@cf/qwen/qwen3-30b-a3b-fp8', label: 'Qwen3-30B-A3B' },
    flame: { url: '', label: 'Qwen2.5 7B fine-tuned on FLaME-Sim', size: '4.3 GB' } },
  // Usage tracking for the public site. Off by default. To enable, set an endpoint that accepts
  // JSON beacons (see src/shared/track.js). The claude.ai development preview tracks usage
  // through the artifact database instead and ignores this setting.
  analytics: { endpoint: null },
};
