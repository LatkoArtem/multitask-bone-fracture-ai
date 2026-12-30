import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { closest, coursework, outcome, percent, verdict } from '../src/verdict.js'
import { text } from '../src/text.js'

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url)))

test('the limits work as in Python', () => {
  for (const [p, low, high, said] of read('../../tests/verdicts.json')) assert.equal(verdict(p, { low, high }), said, `${p} between ${low} and ${high}`)
})

test('the coursework model has one limit and no doubt', () => {
  assert.deepEqual([0.5, 0.501, 1].map(coursework), ['healthy', 'fracture', 'fracture'])
})

test('an answer "not sure" is neither right nor wrong', () => {
  assert.deepEqual([outcome('fracture', 1), outcome('fracture', 0), outcome('healthy', 1), outcome('healthy', 0), outcome('unsure', 1)], ['right', 'wrong', 'wrong', 'right', 'unsure'])
})

test('the closest images are counted', () => {
  const all = [{ new: 0.1, fractured: 0 }, { new: 0.12, fractured: 1 }, { new: 0.9, fractured: 1 }]
  assert.deepEqual(closest(0.11, all, 2), [1, 2])
  assert.deepEqual(closest(0.11, all), [2, 3])
})

test('percents are never rounded to a false zero', () => {
  assert.deepEqual([0, 0.001, 0.07, 0.9999].map(percent), ['0%', '<1%', '7%', '100%'])
})

test('both languages have the same words', () => {
  const shape = x => (x && typeof x === 'object' && !Array.isArray(x) ? Object.fromEntries(Object.entries(x).sort(([a], [b]) => (a < b ? -1 : 1)).map(([k, v]) => [k, shape(v)])) : Array.isArray(x) ? x.length : typeof x)
  assert.deepEqual(shape(text.uk), shape(text.en))
})

test('the page shows the same answers as the test run', () => {
  const data = read('../src/data.json')
  const file = read('../../results/limits.json')
  assert.deepEqual(data.limits, { low: file.low, high: file.high })
  const rows = readFileSync(new URL('../../results/test_predictions.csv', import.meta.url), 'utf8').trim().split(/\r?\n/).slice(1).map(r => r.split(','))
  assert.equal(data.all.length, rows.length)
  for (const [i, [name, fractured, old, fresh, said]] of rows.entries()) {
    const x = data.all[i]
    assert.deepEqual([`${x.id}.jpg`, x.fractured, x.old, x.new], [name, +fractured, +old, +fresh])
    assert.equal(verdict(x.new, data.limits), said)
  }
  for (const c of data.cases) assert.equal(data.all.find(x => x.id === c.id).new, c.new)
})
