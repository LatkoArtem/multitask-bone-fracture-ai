import '@fontsource-variable/source-sans-3/wght.css'
import './style.css'
import data from './data.json'
import { text } from './text.js'
import { queue } from './queue.js'
import { viewer } from './viewer.js'
import { closest, coursework, fit, outcome, percent, strange, verdict } from './verdict.js'

const $ = (s, root = document) => root.querySelector(s)
const { limits, cases, all, table, sizes, sent } = data
const file = c => `${import.meta.env.BASE_URL}cases/${c.id}.jpg`
const icon = name => `<svg><use href="#i-${name}" /></svg>`
const saved = (key, value) => { try { return value === undefined ? localStorage.getItem(key) : localStorage.setItem(key, value) } catch { return null } }

let language = saved('language') === 'uk' ? 'uk' : 'en'
let t = text[language]
// What is on the screen: the case, both answers, where the numbers come from, and the marked place.
let now = { case: cases[0], old: cases[0].old, new: cases[0].new, state: 'recorded' }
let ready = false // the classifiers are loaded
let placeReady = false
const window_ = viewer($('.viewer'))
const number = x => (language === 'uk' ? String(x).replace('.', ',') : String(x))

// Replaces the content only when it is new, so that a screen reader does not repeat it.
const put = (box, html) => box.last === html || (box.innerHTML = box.last = html)

// ── answers ───────────────────────────────────────────────────────────────
const loaded = {} // bytes of every model that have arrived
let worker, answer
async function send(job, c) {
  const blob = c && (c.blob ?? (await (await fetch(file(c))).blob()))
  if (!worker) {
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
    worker.onmessage = ({ data: m }) => {
      if (m.loading) return (loaded[m.loading] = m.got), progress()
      m.error ? answer.reject(m) : answer.resolve(m)
    }
    worker.onerror = () => {
      worker = null
      ready = placeReady = false
      answer?.reject({ error: 'failed' })
    }
  }
  return new Promise((resolve, reject) => {
    answer = { resolve, reject }
    worker.postMessage({ job, blob })
  })
}
const ask = queue(send)

const MB = bytes => Math.round(bytes / 1e6)
const READERS = ['coursework', 'ensemble']
// How much of a download has arrived, in megabytes: [got, of how many]. The files come compressed, so the share is counted
// in unpacked bytes. The first model to be loaded brings the engine with it.
function arrived(...models) {
  const sum = of => models.reduce((n, name) => n + (of[name] ?? 0), 0)
  const total = sum(sent) + (ready || placeReady ? 0 : sent.engine)
  return [MB((total * sum(loaded)) / sum(sizes)), MB(total)]
}
function progress() {
  if (now.state === 'loading') state()
  if (now.place === 'working') placeBox()
}

async function classify() {
  const mine = now, wanted = () => mine === now
  Object.assign(mine, { state: ready ? 'working' : 'loading', error: null })
  readings()
  try {
    if (!ready) await ask(wanted, 'warm')
    if (!wanted()) return
    ready = true
    mine.state = 'working'
    state()
    const said = await ask(wanted, 'classify', mine.case)
    if (wanted()) Object.assign(mine, said, { state: 'computed' })
  } catch (e) {
    Object.assign(mine, { state: 'error', error: e.error ?? 'network' })
  }
  if (wanted()) readings()
}

async function locate() {
  const mine = now, wanted = () => mine === now
  mine.place = 'working'
  placeBox()
  try {
    const found = await ask(wanted, 'locate', mine.case)
    if (!found) return
    placeReady = true
    if (!wanted()) return
    mine.share = window_.place(found.place, found.side)
    mine.place = 'shown'
  } catch (e) {
    mine.place = 'error'
    mine.placeError = e.error ?? 'network'
  }
  if (!wanted()) return
  placeBox()
  if (mine.share) toScreen()
}

// ── the screen ────────────────────────────────────────────────────────────
const caseName = c => (c.blob ? c.name : `${t.partNames[c.part]}, ${c.id.replace('IMG000', '')}`)

function open(c) {
  const mine = now = { case: c, old: c.old, new: c.new, state: c.blob ? 'loading' : 'recorded' }
  const shown = window_.show(c.blob ? URL.createObjectURL(c.blob) : file(c), c.w, c.h)
  if (c.polygons?.length) window_.outline(c.polygons, c.w, c.h)
  if (!c.blob) history.replaceState(null, '', `#${c.id}`)
  frame()
  readings()
  for (const b of document.querySelectorAll('.cases button')) b.setAttribute('aria-pressed', b.dataset.id === c.id)
  reveal()
  if (!c.blob) return shown.catch(() => {}), (ready || worker) && classify()
  // Your own file is read only when it opens as a picture: nobody should download the models to learn that it does not.
  const refuse = error => mine === now && (Object.assign(mine, { state: 'error', error }), readings())
  shown.then(([w, h]) => (fit(w, h) ? mine === now && classify() : refuse('small')), () => refuse('unreadable'))
}

// Brings the chosen row into the visible part of its list. scrollIntoView would move the page as well.
function reveal() {
  const box = $('.cases'), row = $('.cases [aria-pressed=true]')
  if (!row) return
  const [a, b] = [box, row].map(e => e.getBoundingClientRect())
  if (b.top < a.top || b.bottom > a.bottom) box.scrollTop += b.top + b.height / 2 - a.top - a.height / 2
  if (b.left < a.left || b.right > a.right) box.scrollLeft += b.left + b.width / 2 - a.left - a.width / 2
}

// Scrolls to the X-ray unless most of it is already in view.
function toScreen() {
  const screen = $('.screen'), { top, bottom, height } = screen.getBoundingClientRect()
  if (Math.min(bottom, innerHeight) - Math.max(top, 0) < height * 0.7) screen.scrollIntoView({ block: 'start' })
}

function frame() {
  const c = now.case
  $('.name').textContent = caseName(c)
  window_.describe(c.blob ? t.ownName : `${t.viewer}: ${caseName(c)}. ${c.fractured ? t.truthBroken : t.truthWhole}`)
  layers()
}

// What lies over the picture: the outline drawn by people and the place marked by the network.
function layers() {
  const has = !!now.case.polygons?.length, marked = now.place === 'shown' && !!now.share
  $('.people').hidden = !has
  $('.place-slide').hidden = !marked
  $('.layers').hidden = !has && !marked
  $('.outline').toggleAttribute('hidden', !has || !$('[name=outline]').checked)
}

function reading(which) {
  const p = now[which], box = $(`[data-model=${which}]`), old = which === 'old'
  box.hidden = p === undefined && now.state === 'error'
  if (p === undefined) {
    box.innerHTML = `<h3>${t[which]}</h3><p class="wait"></p>`
    return
  }
  const said = old ? coursework(p) : verdict(p, limits)
  const got = now.case.fractured === undefined ? null : outcome(said, now.case.fractured)
  const ends = old ? { healthy: 0.5, fracture: 1 } : { healthy: limits.low, unsure: limits.high, fracture: 1 }
  const zones = Object.entries(ends).map(([name, to], i, all) => ({ name, from: i ? all[i - 1][1] : 0, to }))
  // The first zone of the second version is narrower than its name, so the names may start a little later than the zones.
  const columns = old ? '1fr 1fr' : `20% ${limits.high * 100 - 20}% 1fr`
  box.dataset.said = said
  box.innerHTML = `
    <h3>${t[which]}</h3>${got ? `<p class="mark ${got}">${icon(got)}${t[marks[got]]}</p>` : ''}
    <p class="verdict">${icon(said)}<span>${t[said]}${said === 'unsure' ? `<small>${t.doctor}</small>` : ''}</span></p>
    <p class="chance"><span>${t.chance}</span> <b>${percent(p)}</b></p>
    <div class="strip" aria-hidden="true">${zones.map(z => `<i class="${z.name}" style="width:${(z.to - z.from) * 100}%"></i>`).join('')}<u style="left:${Math.min(Math.max(p * 100, 0.8), 99.2)}%"></u></div>
    <p class="zones" style="grid-template-columns:${columns}">${zones.map(z => `<span${z.name === said ? ' class="here"' : ''}>${t.zones[z.name]}<small>${percent(z.from).replace('%', '')}–${percent(z.to)}</small></span>`).join('')}</p>`
}
const marks = { right: 'right', wrong: 'wrong', unsure: 'undecided' }

function readings() {
  const c = now.case, known = c.fractured !== undefined, odd = strange(now), failed = now.state === 'error' && now.new === undefined
  const [look, name, words] = odd ? ['odd', 'note', t.strange] : failed ? ['', 'note', t.noAnswer] : !known ? ['', 'note', t.truthUnknown] : c.fractured ? ['', 'fracture', t.truthBroken] : ['', 'healthy', t.truthWhole]
  $('.truth').className = `truth ${look}`
  $('.truth').innerHTML = `${icon(name)}<span>${words}</span>`
  $('.readings').classList.toggle('odd', odd)
  reading('old')
  reading('new')
  const given = all.map(x => x.old)
  const lines = now.new === undefined || odd ? [] : [t.meaning(...closest(now.new, all, 40, c.id)), t.oldMeaning(percent(Math.min(...given)), percent(Math.max(...given)))]
  $('.meaning').innerHTML = lines.map(x => `<p>${x}</p>`).join('')
  state()
  placeBox()
}

// Where the numbers come from, and what is happening to them.
function state() {
  const own = !!now.case.blob, recorded = own ? '' : `${t.recorded} `
  const button = label => `<button type="button" class="plain" data-run>${label}</button>`
  const refused = now.state === 'error' && own && ['unreadable', 'small'].includes(now.error)
  $('.refused').hidden = !refused
  if (refused) {
    window_.hide()
    $('.refused p').textContent = t.errors[now.error]
  }
  $('.readings').dataset.state = now.state
  put($('.state'), {
    recorded: () => `<p>${recorded}</p>${button(t.compute(arrived(...READERS)[1]))}`,
    loading: () => {
      const [got, total] = arrived(...READERS)
      return `<p>${recorded}${got < total ? t.loading(got, total) : t.starting}</p><progress max="${total}" value="${got}" aria-label="${t.starting}"></progress>`
    },
    working: () => `<p>${t.working}</p><progress aria-label="${t.working}"></progress>`,
    computed: () => {
      const i = now.bones.indexOf(Math.max(...now.bones)), before = now.case.new
      return `<p><span class="fresh">${t.computed(number(now.seconds.toFixed(1)))}</span>${strange(now) ? '' : ` ${t.part(t.parts[i], percent(now.bones[i]))}`}</p>${before === undefined || percent(before) === percent(now.new) ? '' : `<p>${t.differs(percent(before))}</p>`}`
    },
    error: () => (refused ? '' : `<p class="alert">${recorded}${t.errors[now.error]}</p>${now.error === 'missing' ? '' : button(t.retry)}`),
  }[now.state]())
}

function placeBox() {
  const said = now.new === undefined ? null : verdict(now.new, limits), button = label => `<button type="button" class="main" data-place>${label}</button>`
  const [got, total] = arrived('segmenter')
  put($('.place-box'), !said || strange(now) ? ''
    : said === 'healthy' ? `<p>${t.noPlace}</p>`
    : now.place === 'working' ? (got < total && !placeReady ? `<p role="status">${t.findLoading(got, total)}</p><progress max="${total}" value="${got}" aria-label="${t.finding}"></progress>` : `<p role="status">${t.finding}</p><progress aria-label="${t.finding}"></progress>`)
    : now.place === 'shown' ? `<p>${now.share ? t.found(share(now.share)) : t.nothing}</p>`
    : now.place === 'error' ? `<p class="alert" role="status">${now.placeError === 'failed' ? t.errors.failed : t.placeLost}</p>${button(t.retry)}`
    : button(placeReady ? t.findAgain : t.find(total)))
  layers()
}
const share = x => number(`${(x * 100).toFixed(1)}%`)

function list() {
  $('.cases').innerHTML = cases.map(c => {
    const said = verdict(c.new, limits), got = outcome(said, c.fractured)
    return `<li><button type="button" data-id="${c.id}" aria-pressed="${c === now.case}">
      <img src="${file(c)}" alt="" width="44" height="54" loading="lazy" decoding="async" />
      <span class="about"><b>${t.partNames[c.part]}</b><em>${c.fractured ? t.broken : t.whole}</em></span>
      <span class="mark ${got}" title="${t.new}: ${t[said]}">${icon(got)}<span>${t[marks[got]]}</span></span></button></li>`
  }).join('')
}

function results() {
  $('[data-t=resultsTitle]').textContent = t.resultsTitle(all.length)
  // A ringed mark is in the list and can be opened. Both models show the same X-rays, so Tab stops only at those of the second one.
  const dot = (x, key) => {
    const c = cases.find(c => c.id === x.id), words = `${c ? `${caseName(c)}: ` : ''}${x.fractured ? t.broken : t.whole}, ${percent(x[key])}`
    return `<i class="${x.fractured ? 'b' : ''}${c ? ' on' : ''}" title="${words}">${c ? `<button type="button" data-id="${x.id}" aria-label="${words}"${key === 'old' ? ' tabindex="-1"' : ''}></button>` : ''}</i>`
  }
  $('.crowds').innerHTML = [['old', t.crowdOld, coursework, ['healthy', 'fracture']], ['new', t.crowdNew, p => verdict(p, limits), ['healthy', 'unsure', 'fracture']]].map(([key, name, say, zones]) => `
    <figure class="crowd ${key}"><figcaption>${name}</figcaption>${zones.map(zone => {
      const here = all.filter(x => say(x[key]) === zone).sort((a, b) => a.fractured - b.fractured || a[key] - b[key])
      const broken = here.filter(x => x.fractured).length
      return `<div class="zone ${zone}"><p><b>${t[zone]}</b><span>${t.crowd[zone](here.length - broken, broken)}</span></p>
        <div class="dots">${here.map(x => dot(x, key)).join('')}</div></div>`
    }).join('')}</figure>`).join('') + `<p class="key"><span><i></i>${t.crowdWhole}</span><span><i class="b"></i>${t.crowdBroken}</span><span><i class="on"></i>${t.crowdOpen}</span></p>`
  const show = (k, v) => number(k === 'AUC' || k === 'calibration error' ? v.toFixed(2) : `${Math.round(v * 100)}%`)
  $('.results table').innerHTML = `<thead><tr><td></td><th scope="col">${t.old}</th><th scope="col">${t.new}</th></tr></thead><tbody>${Object.entries(t.rows).map(([k, name]) => `
    <tr><th scope="row">${name}</th>${['old', 'new'].map(m => `<td>${show(k, table[m][k][0])}<small>${show(k, table[m][k][1])} – ${show(k, table[m][k][2])}</small></td>`).join('')}</tr>`).join('')}</tbody>`
  const say = all.map(x => [verdict(x.new, limits), x.fractured])
  const count = (v, f) => say.filter(([a, b]) => a === v && !!b === f).length
  const of = f => all.filter(x => !!x.fractured === f).length
  $('.honest').textContent = t.honest(count('unsure', true) + count('unsure', false), all.length, count('healthy', true), of(true), count('fracture', false), of(false))
  const helped = all.filter(x => data.treated.includes(x.id)).map(x => verdict(x.new, limits)), bare = all.filter(x => x.fractured && !data.treated.includes(x.id)).map(x => verdict(x.new, limits))
  const how = (list, v) => list.filter(x => x === v).length
  $('.facts-text').innerHTML = t.facts(t.limitsFact(percent(limits.low), percent(limits.high)), t.treatedFact(helped.length, how(helped, 'healthy'), bare.length, how(bare, 'fracture'), how(bare, 'healthy'))).map(x => `<p>${x}</p>`).join('')
}

function speak(next) {
  language = next
  t = text[next]
  document.documentElement.lang = next
  document.title = t.pageTitle
  for (const e of document.querySelectorAll('[data-t]')) if (typeof t[e.dataset.t] === 'string') e.textContent = t[e.dataset.t]
  for (const e of document.querySelectorAll('[data-label]')) e.setAttribute('aria-label', t[e.dataset.label])
  for (const e of document.querySelectorAll('button[data-do]:not(.plain)')) e.title = t[e.dataset.label]
  for (const b of document.querySelectorAll('[data-language]')) b.setAttribute('aria-pressed', b.dataset.language === next)
  $('.credits').innerHTML = t.credits
  list()
  frame()
  readings()
  results()
}

// ── what people do ────────────────────────────────────────────────────────
document.addEventListener('click', e => {
  const say = e.target.closest('[data-language]')
  if (say) return saved('language', say.dataset.language), speak(say.dataset.language)
  let chosen = e.target.closest('[data-id]')
  if (chosen) {
    const dots = chosen.closest('.dots')
    // Under a finger the ringed marks are larger than they look and may overlap: the closest one counts.
    const far = b => { const r = b.getBoundingClientRect(); return Math.hypot(r.x + r.width / 2 - e.clientX, r.y + r.height / 2 - e.clientY) }
    if (dots && e.detail) chosen = [...dots.querySelectorAll('button')].sort((a, b) => far(a) - far(b))[0]
    open(cases.find(c => c.id === chosen.dataset.id))
    if (dots) $('.window').focus({ preventScroll: true })
    toScreen()
  }
  if (e.target.closest('[data-choose]')) $('.own input').click()
  if (e.target.closest('[data-run]')) classify()
  if (e.target.closest('[data-place]')) locate()
})
$('[name=outline]').addEventListener('change', layers)

function own(blob) {
  if (!blob) return
  open({ blob, name: blob.name || t.ownName })
  toScreen()
}
$('.own input').addEventListener('change', e => {
  own(e.target.files[0])
  e.target.value = '' // the same file may be chosen again
})
const drop = $('.drop')
document.addEventListener('dragover', e => {
  if (![...e.dataTransfer.types].includes('Files')) return
  e.preventDefault()
  drop.hidden = false
})
document.addEventListener('dragleave', e => e.relatedTarget || (drop.hidden = true))
document.addEventListener('drop', e => {
  e.preventDefault()
  drop.hidden = true
  own(e.dataTransfer.files[0])
})
document.addEventListener('paste', e => own([...(e.clipboardData?.files ?? [])][0]))

speak(language)
open(cases.find(c => `#${c.id}` === location.hash) ?? cases[0])
// On a computer the models start loading by themselves once the page has settled. A phone may be on mobile data, so there it takes a tap.
const start = () => now.state === 'recorded' && classify()
if (matchMedia('(min-width: 900px)').matches && !navigator.connection?.saveData) {
  addEventListener('load', () => (window.requestIdleCallback ?? setTimeout)(start, { timeout: 2000 }))
}
