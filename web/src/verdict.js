// The same rule as verdict() in src/ensemble.py. Both are tested on tests/verdicts.json.
export const verdict = (p, { low, high }) => (p < low ? 'healthy' : p >= high ? 'fracture' : 'unsure')

// The coursework had one limit, a half, and no way to say "not sure".
export const coursework = p => (p > 0.5 ? 'fracture' : 'healthy')

export const outcome = (said, fractured) => (said === 'unsure' ? 'unsure' : (said === 'fracture') === !!fractured ? 'right' : 'wrong')

// How many of the other test images with the closest probabilities had a fracture: [fractured, of how many].
export function closest(p, all, count = 40, self) {
  const near = all.filter(x => x.id !== self || self === undefined).sort((a, b) => Math.abs(a.new - p) - Math.abs(b.new - p)).slice(0, count)
  return [near.filter(x => x.fractured).length, near.length]
}

export const percent = p => (p > 0 && p < 0.005 ? '<1%' : `${Math.round(p * 100)}%`)

// The size at which a picture is read: at most 3000 pixels on the longer side. Null when it is too small for the models.
export function fit(w, h) {
  const size = [w, h].map(x => Math.round(x * Math.min(1, 3000 / Math.max(w, h))))
  return Math.min(...size) < 32 ? null : size
}

// A picture that cannot be an X-ray: `colour` is the share of coloured points, `spread` the standard deviation of its
// brightness. Among the 2,359 images of the training and validation parts the flattest one has 13.5.
export const strange = ({ colour, spread }) => colour > 0.05 || spread < 6
