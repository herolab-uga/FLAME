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
  // Usage tracking for the public site. Off by default. To enable, set an endpoint that accepts
  // JSON beacons (see src/shared/track.js). The claude.ai development preview tracks usage
  // through the artifact database instead and ignores this setting.
  analytics: { endpoint: null },
};
