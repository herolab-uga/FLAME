// Colours of the semantic mesh: the capture's ~60 classes fold into a few groups, so the view reads at a glance.
// Three categorical hues (the most that stay apart for every pair and for colour-blind readers, checked with the
// dataviz validator) for the furniture the robot works around, and neutrals for the building itself.
export const SEM_GROUPS = [
  { key: 'tables', name: 'Desks and tables', color: '#257de0', classes: ['desk', 'table', 'counter', 'coffee table', 'dining table', 'workbench', 'nightstand'] },
  { key: 'seats', name: 'Chairs and sofas', color: '#f47230', classes: ['office chair', 'chair', 'sofa', 'couch', 'stool', 'bench', 'armchair', 'seat'] },
  { key: 'storage', name: 'Cabinets, shelves and boxes', color: '#00b894', classes: ['cabinet', 'shelf', 'bookshelf', 'shelves', 'drawer', 'box', 'boxes', 'crate', 'wardrobe', 'dresser', 'locker', 'file cabinet', 'storage'] },
  { key: 'other', name: 'Other objects', color: '#8f98a3', classes: [] },
  { key: 'doors', name: 'Doors', color: '#6f6258', classes: ['door', 'doors', 'doorframe', 'door frame'] },
  { key: 'walls', name: 'Walls', color: '#e4e0da', classes: ['wall', 'background', 'frame', 'poster', 'picture', 'window', 'ceiling', 'baseboard', 'curtain', 'whiteboard', 'board', 'column', 'pillar', 'blinds'] },
  { key: 'floor', name: 'Floor', color: '#cfc9bf', classes: ['floor', 'carpet', 'rug', 'mat', 'floor mat'] },
];
const OF = new Map(SEM_GROUPS.flatMap((g) => g.classes.map((c) => [c, g])));
/** The group of a class name (unknown classes are other objects). */
export const semGroup = (name) => OF.get(String(name).toLowerCase().trim()) ?? SEM_GROUPS.find((g) => g.key === 'other');
