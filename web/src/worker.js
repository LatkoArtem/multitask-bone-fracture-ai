// Everything heavy happens here, so that the page stays responsive: the models, the decoding, the answers.
import * as ort from 'onnxruntime-web/wasm'
import { fit } from './verdict.js'

ort.env.wasm.numThreads = 1 // more threads need headers that GitHub Pages does not send

const opened = {}

async function open(name) {
  const lost = () => { throw new Error('network') }
  const answer = await fetch(`${import.meta.env.BASE_URL}models/${name}.onnx`).catch(lost)
  if (answer.status === 404 || answer.headers.get('content-type')?.includes('text/html')) throw new Error('missing')
  if (!answer.ok) lost()
  const parts = []
  let got = 0
  for (const reader = answer.body.getReader(); ;) {
    const { done, value } = await reader.read().catch(lost)
    if (done) break
    parts.push(value)
    got += value.length
    postMessage({ loading: name, got })
  }
  const bytes = new Uint8Array(got)
  let at = 0
  for (const part of parts) (bytes.set(part, at), (at += part.length))
  return ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    extra: { session: { disable_quant_qdq: '1' } }, // unpack the 8-bit weights once, now, and not at every answer
  })
}

const model = name => (opened[name] ??= open(name).catch(e => {
  delete opened[name] // the next try starts again
  throw e
}))

// H x W x 3, 8 bits: the models resize it themselves.
async function pixels(blob) {
  const picture = await createImageBitmap(blob).catch(() => { throw new Error('unreadable') })
  const size = fit(picture.width, picture.height)
  if (!size) throw new Error('small')
  const [w, h] = size
  const c = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true })
  c.fillRect(0, 0, w, h) // transparent places are black, as on a film
  c.drawImage(picture, 0, 0, w, h)
  const rgba = c.getImageData(0, 0, w, h).data
  const rgb = new Uint8Array(w * h * 3)
  let colour = 0, sum = 0, squares = 0
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    const [r, g, b] = [(rgb[j] = rgba[i]), (rgb[j + 1] = rgba[i + 1]), (rgb[j + 2] = rgba[i + 2])]
    if (Math.max(r, g, b) - Math.min(r, g, b) > 40) colour++
    const grey = (r + g + b) / 3
    sum += grey
    squares += grey * grey
  }
  const n = w * h
  return { image: new ort.Tensor('uint8', rgb, [h, w, 3]), colour: colour / n, spread: Math.sqrt(Math.max(0, squares / n - (sum / n) ** 2)) }
}

const jobs = {
  async warm() {
    await Promise.all([model('coursework'), model('ensemble')])
    return {}
  },
  async classify(blob) {
    const [old, fresh] = await Promise.all([model('coursework'), model('ensemble')])
    const start = performance.now()
    const { image, colour, spread } = await pixels(blob)
    const a = await old.run({ image })
    const b = await fresh.run({ image })
    return { old: a.fracture.data[0], new: b.fracture.data[0], bones: [...b.bones.data], colour, spread, seconds: (performance.now() - start) / 1000 }
  },
  async locate(blob) {
    const segmenter = await model('segmenter')
    const { image } = await pixels(blob)
    const { place } = await segmenter.run({ image })
    return { place: place.data, side: place.dims[0] }
  },
}

// The page sends the next job only after the answer to the last one: see queue.js.
onmessage = async ({ data: { job, blob } }) => {
  try {
    postMessage(await jobs[job](blob))
  } catch (e) {
    postMessage({ error: ['missing', 'network', 'unreadable', 'small'].includes(e.message) ? e.message : 'failed', detail: String(e) })
  }
}
