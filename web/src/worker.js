// Everything heavy happens here, so that the page stays responsive: the models, the decoding, the answers.
import * as ort from 'onnxruntime-web/wasm'

ort.env.wasm.numThreads = 1 // more threads need headers that GitHub Pages does not send

const LARGEST = 3000 // pixels on the longer side
const opened = {}

async function open(name) {
  const answer = await fetch(`${import.meta.env.BASE_URL}models/${name}.onnx`)
  if (!answer.ok || answer.headers.get('content-type')?.includes('text/html')) throw new Error('missing')
  const total = +answer.headers.get('content-length') || 0
  const parts = []
  let got = 0
  for (const reader = answer.body.getReader(); ;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
    got += value.length
    postMessage({ loading: name, got, total })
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
  const shrink = Math.min(1, LARGEST / Math.max(picture.width, picture.height))
  const [w, h] = [Math.round(picture.width * shrink), Math.round(picture.height * shrink)]
  if (Math.min(w, h) < 32) throw new Error('small')
  const c = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true })
  c.fillRect(0, 0, w, h) // transparent places are black, as on a film
  c.drawImage(picture, 0, 0, w, h)
  const rgba = c.getImageData(0, 0, w, h).data
  const rgb = new Uint8Array(w * h * 3)
  let colour = 0
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    const [r, g, b] = [(rgb[j] = rgba[i]), (rgb[j + 1] = rgba[i + 1]), (rgb[j + 2] = rgba[i + 2])]
    if (Math.max(r, g, b) - Math.min(r, g, b) > 40) colour++
  }
  return { image: new ort.Tensor('uint8', rgb, [h, w, 3]), colour: colour / (w * h) }
}

const jobs = {
  async warm() {
    await Promise.all([model('coursework'), model('ensemble')])
    return {}
  },
  async classify(blob) {
    const [old, fresh] = await Promise.all([model('coursework'), model('ensemble')])
    const start = performance.now()
    const { image, colour } = await pixels(blob)
    const a = await old.run({ image })
    const b = await fresh.run({ image })
    return { old: a.fracture.data[0], new: b.fracture.data[0], bones: [...b.bones.data], colour, seconds: (performance.now() - start) / 1000 }
  },
  async locate(blob) {
    const segmenter = await model('segmenter')
    const { image } = await pixels(blob)
    const { place } = await segmenter.run({ image })
    return { place: place.data, side: place.dims[0] }
  },
}

// One at a time: two answers at once would only slow each other down.
let queue = Promise.resolve()
onmessage = ({ data: { id, job, blob } }) => {
  queue = queue.then(async () => {
    try {
      postMessage({ id, ...(await jobs[job](blob)) })
    } catch (e) {
      postMessage({ id, error: ['missing', 'unreadable', 'small'].includes(e.message) ? e.message : 'failed', detail: String(e) })
    }
  })
}
