import '@fontsource-variable/source-sans-3/wght.css'
import './style.css'
import data from './data.json'
import { text } from './text.js'
import { viewer } from './viewer.js'
import { closest, coursework, outcome, percent, verdict } from './verdict.js'

const $ = (s, root = document) => root.querySelector(s)
const { limits, cases, all, table, sizes } = data
const file = c => `${import.meta.env.BASE_URL}cases/${c.id}.jpg`
const icon = name => `<svg><use href="#i-${name}" /></svg>`
const saved = (key, value) => { try { return value === undefined ? localStorage.getItem(key) : localStorage.setItem(key, value) } catch { return null } }

let language = saved('language') === 'uk' ? 'uk' : 'en'
let t = text[language]
// What is on the screen: the case, both answers, where the numbers come from, and the marked place.
let now = { case: cases[0], old: cases[0].old, new: cases[0].new, state: 'recorded' }
let ready = false // the classifiers are loaded
let placeReady = false
let load = null // { got, total } while they are loading
const window_ = viewer($('.viewer'))
const number = x => (language === 'uk' ? String(x).replace('.', ',') : String(x))

// ── answers ───────────────────────────────────────────────────────────────
let worker, last = 0
const waiting = new Map()
const loaded = {}
function ask(job, blob) {
  if (!worker) {
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
    worker.onmessage = ({ data: m }) => {
      if (m.loading) {
        loaded[m.loading] = m.got
        return progress()
      }
      const { resolve, reject } = waiting.get(m.id)
      waiting.delete(m.id)
      m.error ? reject(m) : resolve(m)
    }
    worker.onerror = () => {
      for (const { reject } of waiting.values()) reject({ error: 'failed' })
      waiting.clear()
      worker = null
    }
  }
  return new Promise((resolve, reject) => {
    waiting.set(++last, { resolve, reject })
    worker.postMessage({ id: last, job, blob })
  })
}

const MB = bytes => Math.round(bytes / 1e6)
function progress() {
  if (ready) return
  load = { got: (loaded.coursework ?? 0) + (loaded.ensemble ?? 0), total: sizes.coursework + sizes.ensemble }
  if (now.state === 'loading') state()
}

const picture = async c => c.blob ?? (await fetch(file(c))).blob()

async function classify() {
  const mine = now
  mine.state = ready ? 'working' : 'loading'
  mine.error = null
  state()
  try {
    if (!ready) await ask('warm')
    ready = true
    if (mine !== now) return
    mine.state = 'working'
    state()
    Object.assign(mine, await ask('classify', await picture(mine.case)), { state: 'computed' })
  } catch (e) {
    Object.assign(mine, { state: 'error', error: e.error ?? 'failed' })
  }
  if (mine === now) readings()
}

async function locate() {
  const mine = now
  mine.place = 'working'
  placeBox()
  try {
    const { place, side } = await ask('locate', await picture(mine.case))
    placeReady = true
    if (mine !== now) return
    mine.share = window_.place(place, side)
    mine.place = 'shown'
  } catch (e) {
    mine.place = 'error'
    mine.placeError = e.error ?? 'failed'
  }
  if (mine === now) placeBox()
}

// ── the screen ────────────────────────────────────────────────────────────
const caseName = c => (c.blob ? c.name : `${t.partNames[c.part]}, ${c.id.replace('IMG000', '')}`)

function open(c) {
  now = { case: c, old: c.old, new: c.new, state: c.blob ? 'loading' : 'recorded' }
  window_.show(c.blob ? URL.createObjectURL(c.blob) : file(c), '', c.w, c.h)
  if (c.polygons?.length) window_.outline(c.polygons, c.w, c.h)
  if (!c.blob) history.replaceState(null, '', `#${c.id}`)
  frame()
  readings()
  for (const b of document.querySelectorAll('.cases button')) b.setAttribute('aria-pressed', b.dataset.id === c.id)
  if (c.blob || ready || worker) classify()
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
  if (p === undefined) {
    box.innerHTML = `<h3>${t[which]}</h3><p class="verdict wait"><span class="bar"></span></p>`
    return
  }
  const said = old ? coursework(p) : verdict(p, limits)
  const mark = now.case.fractured === undefined ? '' : { right: ['right', t.right], wrong: ['wrong', t.wrong], unsure: ['unsure', t.undecided] }[outcome(said, now.case.fractured)]
  const zones = old ? [['healthy', 0, 0.5], ['fracture', 0.5, 1]] : [['healthy', 0, limits.low], ['unsure', limits.low, limits.high], ['fracture', limits.high, 1]]
  const inner = zones.slice(1).map(z => z[1])
  box.dataset.said = said
  box.innerHTML = `
    <h3>${t[which]}</h3>${mark && `<p class="mark ${mark[0]}">${icon(mark[0])}${mark[1]}</p>`}
    <p class="verdict">${icon(said)}<span>${t[said]}${said === 'unsure' ? `<small>${t.doctor}</small>` : ''}</span><b>${percent(p)}</b></p>
    <div class="strip" role="img" aria-label="${t.strip(percent(p), t[which])}">
      ${zones.map(([name, a, b]) => `<i class="${name}" style="width:${(b - a) * 100}%"></i>`).join('')}
      <u style="left:${Math.min(Math.max(p * 100, 0.8), 99.2)}%"></u>
      ${inner.map(x => `<s style="left:${x * 100}%">${percent(x)}</s>`).join('')}
    </div>`
}

function readings() {
  const c = now.case, known = c.fractured !== undefined
  $('.truth').className = `truth ${known ? (c.fractured ? 'fracture' : 'healthy') : 'unknown'}`
  $('.truth').innerHTML = `${icon(known ? (c.fractured ? 'fracture' : 'healthy') : 'note')}<span>${known ? (c.fractured ? t.truthBroken : t.truthWhole) : t.truthUnknown}</span>`
  reading('old')
  reading('new')
  const said = now.new === undefined ? null : verdict(now.new, limits)
  const strange = now.colour > 0.05, given = all.map(x => x.old)
  const lines = !said ? [] : strange ? [t.colourful] : [t.oldMeaning(percent(Math.min(...given)), percent(Math.max(...given))), t.meaning(...closest(now.new, all))]
  if (now.bones && !strange) {
    const i = now.bones.indexOf(Math.max(...now.bones))
    lines.push(t.part(t.parts[i], percent(now.bones[i])))
  }
  $('.meaning').innerHTML = lines.map(x => `<p${strange ? ' class="alert"' : ''}>${x}</p>`).join('')
  state()
  placeBox()
}

function state() {
  const box = $('.state'), button = label => `<button type="button" class="plain" data-run>${label}</button>`
  box.innerHTML = {
    recorded: () => `<span>${t.recorded}</span> ${button(t.compute(MB(sizes.coursework + sizes.ensemble)))}`,
    loading: () => `<span>${load && load.got < load.total ? t.loading(MB(load.got), MB(load.total)) : t.starting}</span><progress max="1" value="${load ? load.got / load.total : 0}" aria-label="${t.starting}"></progress>`,
    working: () => `<span>${t.working}</span>`,
    computed: () => `<span class="fresh">${t.computed(number(now.seconds.toFixed(1)))}</span>`,
    error: () => `<span class="alert">${t.errors[now.case.blob && now.error === 'missing' ? 'missingOwn' : now.error]}</span> ${now.error === 'failed' ? button(t.retry) : ''}`,
  }[now.state]()
}

function placeBox() {
  const box = $('.place-box'), said = now.new === undefined ? null : verdict(now.new, limits)
  if (!said || now.colour > 0.05) box.innerHTML = ''
  else if (said === 'healthy') box.innerHTML = `<p>${t.noPlace}</p>`
  else if (now.place === 'working') box.innerHTML = `<p role="status">${t.finding}</p><progress aria-label="${t.finding}"></progress>`
  else if (now.place === 'shown') box.innerHTML = `<p>${now.share ? t.found(share(now.share)) : t.nothing}</p>`
  else if (now.place === 'error') box.innerHTML = `<p class="alert">${t.errors[now.placeError]}</p>`
  else box.innerHTML = `<button type="button" class="main" data-place>${placeReady ? t.findAgain : t.find(MB(sizes.segmenter))}</button>`
  layers()
}
const share = x => number(`${(x * 100).toFixed(1)}%`)

function list() {
  $('.cases').innerHTML = cases.map(c => {
    const said = verdict(c.new, limits), got = outcome(said, c.fractured)
    return `<li><button type="button" data-id="${c.id}" aria-pressed="${c === now.case}">
      <img src="${file(c)}" alt="" width="44" height="54" loading="lazy" decoding="async" />
      <span><b>${t.partNames[c.part]}</b><em>${c.fractured ? t.broken : t.whole}</em></span>
      <span class="mark ${got}" title="${t.new}: ${t[said]}">${icon(got)}<span>${{ right: t.right, wrong: t.wrong, unsure: t.undecided }[got]}</span></span></button></li>`
  }).join('')
}

function results() {
  $('[data-t=resultsTitle]').textContent = t.resultsTitle(all.length)
  const shown = new Set(cases.map(c => c.id))
  $('.crowds').innerHTML = [['old', t.crowdOld, coursework, ['healthy', 'fracture']], ['new', t.crowdNew, p => verdict(p, limits), ['healthy', 'unsure', 'fracture']]].map(([key, name, say, zones]) => `
    <figure class="crowd ${key}"><figcaption>${name}</figcaption>${zones.map(zone => {
      const here = all.filter(x => say(x[key]) === zone).sort((a, b) => a.fractured - b.fractured || a[key] - b[key])
      const broken = here.filter(x => x.fractured).length
      return `<div class="zone ${zone}"><p><b>${t[zone]}</b><span>${t.crowd[zone](here.length - broken, broken)}</span></p>
        <div class="dots" aria-hidden="true">${here.map(x => `<i class="${x.fractured ? 'b' : ''}${shown.has(x.id) ? ' on' : ''}" ${shown.has(x.id) ? `data-id="${x.id}"` : ''} title="${x.fractured ? t.broken : t.whole}, ${percent(x[key])}"></i>`).join('')}</div></div>`
    }).join('')}</figure>`).join('') + `<p class="key"><i></i>${t.crowdWhole}<i class="b"></i>${t.crowdBroken}</p>`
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
  const chosen = e.target.closest('[data-id]')
  if (chosen) {
    open(cases.find(c => c.id === chosen.dataset.id))
    if (chosen.closest('.crowds') || matchMedia('(max-width: 899px)').matches) $('.viewer').scrollIntoView({ block: 'start' })
  }
  if (e.target.closest('[data-run]')) classify()
  if (e.target.closest('[data-place]')) locate()
})
$('[name=outline]').addEventListener('change', layers)

function own(blob) {
  if (blob) open({ blob, name: blob.name || t.ownName })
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
