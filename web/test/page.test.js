// Opens the built page in Chrome and does what people do. Needs `npm run build` and an installed Chrome, no other package:
// Chrome is driven through its debugging port. The server below decides what happens to the models: they hang, get lost or are missing.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { extname, join } from 'node:path'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'

const DIST = process.env.DIST ?? fileURLToPath(new URL('../dist', import.meta.url))
const CHROME = process.env.CHROME ?? ['/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', 'C:/Program Files/Google/Chrome/Application/chrome.exe'].find(existsSync)
const PATH = '/multitask-bone-fracture-ai/'
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.woff2': 'font/woff2' }
const folder = mkdtempSync(join(tmpdir(), 'page-test-'))
let models = 'hang', asked = [], server, chrome, socket, origin, last = 0
const waiting = new Map()

function send(method, params = {}, sessionId) {
  socket.send(JSON.stringify({ id: ++last, method, params, sessionId }))
  return new Promise((resolve, reject) => waiting.set(last, { resolve, reject }))
}
const pause = ms => new Promise(r => setTimeout(r, ms))

before(async () => {
  assert.ok(existsSync(join(DIST, 'index.html')), 'run `npm run build` first')
  assert.ok(CHROME, 'Chrome is not found, give its path in CHROME')
  server = createServer((q, r) => {
    const path = new URL(q.url, 'http://x').pathname.slice(PATH.length) || 'index.html'
    if (path.startsWith('models/')) {
      asked.push(path)
      return models === 'hang' ? undefined : models === 'lost' ? q.socket.destroy() : r.writeHead(404).end()
    }
    const file = join(DIST, path)
    if (!existsSync(file)) return r.writeHead(404).end()
    createReadStream(file).pipe(r.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream' }))
  })
  await new Promise(r => server.listen(0, '127.0.0.1', r))
  origin = `http://127.0.0.1:${server.address().port}${PATH}`
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=0', '--no-first-run', ...(process.env.CI ? ['--no-sandbox'] : []), `--user-data-dir=${join(folder, 'profile')}`, 'about:blank'])
  const address = await new Promise((resolve, reject) => {
    let said = ''
    chrome.stderr.on('data', d => { const found = (said += d).match(/ws:\/\/\S+/); if (found) resolve(found[0]) })
    chrome.on('exit', () => reject(new Error(said)))
  })
  socket = new WebSocket(address)
  socket.onmessage = ({ data }) => {
    const m = JSON.parse(data), call = waiting.get(m.id)
    if (!call) return
    waiting.delete(m.id)
    m.error ? call.reject(new Error(m.error.message)) : call.resolve(m.result)
  }
  await new Promise(r => (socket.onopen = r))
}, { timeout: 60000 })

after(async () => {
  const gone = new Promise(r => chrome.on('exit', r))
  await send('Browser.close').catch(() => {})
  await gone
  server.closeAllConnections()
  server.close()
  rmSync(folder, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })
})

async function visit(width, height, hash = '') {
  asked = []
  const { browserContextId } = await send('Target.createBrowserContext')
  const { targetId } = await send('Target.createTarget', { url: 'about:blank', browserContextId })
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true })
  const on = (method, params) => send(method, params, sessionId)
  const phone = width < 500
  const size = (w, h) => on('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: w < 500 })
  await size(width, height)
  await on('Emulation.setTouchEmulationEnabled', { enabled: phone })
  await on('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] })
  const run = async code => {
    const { result, exceptionDetails } = await on('Runtime.evaluate', { expression: code, awaitPromise: true, returnByValue: true })
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text)
    return result.value
  }
  const until = async (code, why = code) => {
    for (let i = 0; i < 100; i++) {
      if (await run(`!!(${code})`).catch(() => false)) return
      await pause(100)
    }
    assert.fail(`never happened: ${why}. On the page: ${await run('document.body.innerText.slice(0, 900)')}`)
  }
  await on('Page.navigate', { url: origin + hash })
  await until(`document.querySelector('.cases button') && document.querySelector('.picture').naturalWidth`)
  const middle = async selector => run(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); e.scrollIntoView({ block: 'center', inline: 'center' }); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] })()`)
  return {
    run, until, size,
    text: selector => run(`document.querySelector(${JSON.stringify(selector)}).innerText`),
    async press(selector, right = 0) {
      let [x, y] = await middle(selector)
      x += right
      if (phone) {
        await on('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y }] })
        return on('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
      }
      for (const type of ['mousePressed', 'mouseReleased']) await on('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 })
    },
    async drag(selector, dx, dy) {
      const [x, y] = await middle(selector)
      await on('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', buttons: 1, clickCount: 1 })
      for (let i = 1; i <= 10; i++) await on('Input.dispatchMouseEvent', { type: 'mouseMoved', x: x + (dx * i) / 10, y: y + (dy * i) / 10, button: 'left', buttons: 1 }), await pause(20)
      await on('Input.dispatchMouseEvent', { type: 'mouseReleased', x: x + dx, y: y + dy, button: 'left', clickCount: 1 })
    },
    async give(name, bytes) {
      writeFileSync(join(folder, name), bytes)
      const { root } = await on('DOM.getDocument')
      const { nodeId } = await on('DOM.querySelector', { nodeId: root.nodeId, selector: '.own input' })
      await on('DOM.setFileInputFiles', { nodeId, files: [join(folder, name)] })
    },
    close: () => send('Target.disposeBrowserContext', { browserContextId }),
  }
}
const seen = `(() => { const r = document.querySelector('.screen').getBoundingClientRect(); return Math.min(r.bottom, innerHeight) - Math.max(r.top, 0) > r.height * 0.7 })()`
const xray = readFileSync(new URL('../public/cases/IMG0003342.jpg', import.meta.url))

test('on a phone the chosen X-ray comes into view', { timeout: 60000 }, async () => {
  const page = await visit(390, 844)
  for (const from of ['.cases [data-id=IMG0003308]', '.crowd.new [data-id=IMG0003520]']) {
    await page.press(from)
    await page.until(`document.querySelector('.name').textContent.includes(${JSON.stringify(from.slice(-5, -1))})`, `${from} opens`)
    await page.until(seen, `the X-ray is in view after ${from}`)
  }
  await page.run('scrollTo(0, document.body.scrollHeight)')
  await page.give('mine.jpg', xray)
  await page.until(seen, 'my own picture is in view')
  await page.close()
})

test('a zoomed X-ray follows the mouse', { timeout: 60000 }, async () => {
  const page = await visit(1440, 900, '#IMG0003685')
  for (let i = 0; i < 3; i++) await page.press('[data-do=in]')
  await page.drag('.window', 120, -100)
  assert.match(await page.run(`document.querySelector('.stage').style.transform`), /^translate\(120px, -100px\)/)
  await page.close()
})

test('the chosen row is visible in the list', { timeout: 60000 }, async () => {
  const page = await visit(1440, 900, '#IMG0003520')
  assert.ok(await page.run(`(() => { const [a, b] = ['.cases', '.cases [aria-pressed=true]'].map(s => document.querySelector(s).getBoundingClientRect()); return b.top >= a.top && b.bottom <= a.bottom && scrollY === 0 })()`))
  await page.close()
})

test('your own picture never gets numbers of the test run', { timeout: 60000 }, async () => {
  const page = await visit(1440, 900)
  await page.until(`document.querySelector('.state progress')`, 'the models are loading')
  assert.match(await page.text('.state'), /test run.*Loading the models: 0 of 53 MB/s)
  await page.give('mine.jpg', xray)
  await page.until(`document.querySelector('.name').textContent === 'mine.jpg'`)
  await page.until(`document.querySelector('.state progress')`, 'the models are still loading')
  assert.doesNotMatch(await page.text('.state'), /test run/)
  await page.close()
})

test('a file that is not a picture is refused at once, without the models', { timeout: 60000 }, async () => {
  const page = await visit(390, 844)
  const dot = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg==', 'base64')
  for (const [name, bytes, words] of [['notes.png', 'not a picture', /does not open as a picture/], ['dot.png', dot, /too small/]]) {
    await page.give(name, bytes)
    await page.until(`document.querySelector('.name').textContent === '${name}' && document.querySelector('.refused')?.hidden === false`, `${name} is refused`)
    assert.match(await page.text('.refused'), words)
    assert.ok(await page.run(`document.querySelector('.picture').hidden && ![...document.querySelectorAll('.reading')].some(e => e.offsetHeight)`))
  }
  assert.deepEqual(asked, [])
  await page.press('.cases button')
  assert.ok(await page.run(`document.querySelector('.refused').hidden && !document.querySelector('.picture').hidden`))
  await page.close()
})

test('a lost connection is called that, and may be tried again', { timeout: 60000 }, async () => {
  models = 'lost'
  const page = await visit(390, 844, '#IMG0003383')
  await page.press('[data-run]')
  await page.until(`document.querySelector('.state .alert')`, 'an error is shown')
  assert.match(await page.text('.state'), /test run.*did not load.*connection/s)
  await page.press('[data-place]')
  await page.until(`document.querySelector('.place-box .alert')`, 'an error is shown for the place')
  assert.match(await page.text('.place-box'), /did not load.*connection/s)
  models = 'hang'
  await page.press('[data-run]')
  await page.until(`document.querySelector('.state progress')`, 'the models load again')
  assert.match(await page.text('.state'), /0 of 53 MB/)
  // The network that marks the place would now bring the engine with it.
  await page.press('[data-place]')
  await page.until(`document.querySelector('.place-box progress')`, 'the network for the place loads again')
  assert.match(await page.text('.place-box'), /0 of 9 MB/)
  await page.close()
})

test('a finger opens the closest ringed mark of the chart', { timeout: 60000 }, async () => {
  const page = await visit(390, 844)
  for (let width = 320; width <= 1000; width += 7) {
    await page.size(width, 844)
    const near = await page.run(`(() => {
      const at = [...document.querySelectorAll('.dots button')].map(e => { const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2, e.dataset.id] })
      return at.flatMap((a, i) => at.slice(i + 1).filter(b => Math.hypot(a[0] - b[0], a[1] - b[1]) < 24).map(b => a[2] + ' ' + b[2]))
    })()`)
    assert.deepEqual(near, [], `${width} px`)
  }
  // 11 px to the right of a mark a finger is on the wide button of its neighbour already.
  await page.size(390, 844)
  const mark = '.crowd.new [data-id=IMG0003520]'
  assert.equal(await page.run(`(() => { const r = document.querySelector('${mark}').getBoundingClientRect(); return Math.round(document.querySelector('.crowd.new [data-id=IMG0003308]').getBoundingClientRect().x - r.x) })()`), 26)
  await page.press(mark, 11)
  await page.until(`document.querySelector('.name').textContent.includes('3520')`, 'the closest mark opens')
  await page.close()
})

test('nothing covers the tools and nothing sticks out, in both languages', { timeout: 60000 }, async () => {
  const page = await visit(1440, 900, '#IMG0003383')
  for (const language of ['uk', 'en']) {
    await page.press(`[data-language=${language}]`)
    assert.equal(await page.run('document.title'), { uk: 'FracDetect: дві моделі читають один рентген', en: 'FracDetect: two models read one X-ray' }[language])
    for (const width of [1920, 1440, 1366, 1280, 1201, 1200, 1000, 900, 899, 768, 761, 760, 600, 390, 360]) {
      await page.size(width, 800)
      const bad = await page.run(`(() => {
        document.querySelector('.tools').scrollIntoView({ block: 'center' })
        const covered = [...document.querySelectorAll('.tools button, .tools input')].filter(e => { const r = e.getBoundingClientRect(); return r.width && !e.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)) })
        return [...covered.map(e => e.dataset.do ?? e.name), ...(document.documentElement.scrollWidth > innerWidth ? ['the page is too wide'] : [])]
      })()`)
      assert.deepEqual(bad, [], `${language}, ${width} px`)
    }
  }
  await page.close()
})
