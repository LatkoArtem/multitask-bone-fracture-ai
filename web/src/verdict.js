// The same rule as verdict() in src/ensemble.py. Both are tested on tests/verdicts.json.
export const verdict = (p, { low, high }) => (p < low ? 'healthy' : p >= high ? 'fracture' : 'unsure')

// The coursework had one limit, a half, and no way to say "not sure".
export const coursework = p => (p > 0.5 ? 'fracture' : 'healthy')

export const outcome = (said, fractured) => (said === 'unsure' ? 'unsure' : (said === 'fracture') === !!fractured ? 'right' : 'wrong')

// How many of the test images with the closest probabilities had a fracture: [fractured, of how many].
export function closest(p, all, count = 40) {
  const near = [...all].sort((a, b) => Math.abs(a.new - p) - Math.abs(b.new - p)).slice(0, count)
  return [near.filter(x => x.fractured).length, near.length]
}

export const percent = p => (p > 0 && p < 0.005 ? '<1%' : `${Math.round(p * 100)}%`)
