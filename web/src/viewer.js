// The dark window: zoom, drag, light and contrast, the suspected place and the outline drawn by people.
export function viewer(root) {
  const $ = s => root.querySelector(s)
  const [stage, picture, place, outline] = [$('.stage'), $('.picture'), $('.place'), $('.outline')]
  const LARGEST = 8
  let zoom = 1, x = 0, y = 0
  const fingers = new Map()

  function draw() {
    const { width, height } = root.querySelector('.window').getBoundingClientRect()
    const [free, down] = [(width * (zoom - 1)) / 2, (height * (zoom - 1)) / 2]
    x = Math.max(-free, Math.min(free, x))
    y = Math.max(-down, Math.min(down, y))
    stage.style.transform = `translate(${x}px, ${y}px) scale(${zoom})`
    $('.zoom-value').textContent = `${Math.round(zoom * 100)}%`
    $('[data-do=out]').disabled = zoom <= 1
    $('[data-do=in]').disabled = zoom >= LARGEST
    root.classList.toggle('zoomed', zoom > 1)
  }
  // Keeps the point under the pointer where it is. `at` is measured from the middle of the window.
  function to(next, at = [0, 0]) {
    next = Math.max(1, Math.min(LARGEST, next))
    x = at[0] - ((at[0] - x) * next) / zoom
    y = at[1] - ((at[1] - y) * next) / zoom
    zoom = next
    draw()
  }
  const middle = e => {
    const r = $('.window').getBoundingClientRect()
    return [e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2]
  }

  // On a phone brightness and contrast are folded behind one button.
  const fold = () => $('[data-do=tune]').setAttribute('aria-expanded', $('.tools').classList.toggle('open'))
  const actions = { in: () => to(zoom * 1.5), out: () => to(zoom / 1.5), fit: () => to(1), tune: fold, reset }
  root.addEventListener('click', e => actions[e.target.closest('[data-do]')?.dataset.do]?.())

  const area = $('.window')
  area.addEventListener('dblclick', e => to(zoom > 1 ? 1 : 2.5, middle(e)))
  // A plain wheel scrolls the page. With Ctrl, or two fingers on a touchpad, it zooms.
  area.addEventListener('wheel', e => {
    if (!e.ctrlKey && !e.metaKey) return
    e.preventDefault()
    to(zoom * Math.exp(-e.deltaY / 200), middle(e))
  }, { passive: false })
  area.addEventListener('pointerdown', e => {
    fingers.set(e.pointerId, e)
    if (zoom > 1 || fingers.size > 1) area.setPointerCapture(e.pointerId)
  })
  area.addEventListener('pointermove', e => {
    const before = fingers.get(e.pointerId)
    if (!before) return
    if (fingers.size === 2) {
      const other = [...fingers.values()].find(f => f.pointerId !== e.pointerId)
      const far = f => Math.hypot(f.clientX - other.clientX, f.clientY - other.clientY)
      const [a, b] = [middle(e), middle(other)]
      to((zoom * far(e)) / Math.max(far(before), 1), [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
    } else if (zoom > 1) {
      x += e.clientX - before.clientX
      y += e.clientY - before.clientY
      draw()
    }
    fingers.set(e.pointerId, e)
  })
  for (const end of ['pointerup', 'pointercancel', 'pointerleave']) area.addEventListener(end, e => fingers.delete(e.pointerId))
  area.addEventListener('keydown', e => {
    const step = 40
    const keys = { '+': actions.in, '=': actions.in, '-': actions.out, 0: actions.fit, ArrowLeft: () => (x += step), ArrowRight: () => (x -= step), ArrowUp: () => (y += step), ArrowDown: () => (y -= step) }
    if (!keys[e.key] || e.ctrlKey || e.metaKey || (e.key.startsWith('Arrow') && zoom === 1)) return
    e.preventDefault()
    keys[e.key]()
    draw()
  })
  new ResizeObserver(draw).observe(area)

  const light = $('[name=light]'), contrast = $('[name=contrast]'), strength = $('[name=strength]')
  function tune() {
    picture.style.filter = `brightness(${light.value / 100}) contrast(${contrast.value / 100})`
    place.style.opacity = strength.value / 100
    for (const input of [light, contrast, strength]) input.nextElementSibling.textContent = `${input.value}%`
  }
  for (const input of [light, contrast, strength]) input.addEventListener('input', tune)
  function reset() {
    light.value = contrast.value = 100
    strength.value = 60
    tune()
    to(1)
  }
  reset()

  return {
    // Promises the size of the picture. Fails when the file does not open as one.
    show(src, w, h) {
      const fit = () => stage.style.setProperty('--ratio', w / h)
      if (w) fit()
      place.hidden = true
      picture.hidden = false
      outline.replaceChildren()
      to(1)
      return new Promise((resolve, reject) => {
        picture.onload = () => {
          ;[w, h] = [picture.naturalWidth, picture.naturalHeight]
          fit()
          resolve([w, h])
        }
        picture.onerror = reject
        picture.src = src
      })
    },
    hide: () => (picture.hidden = true),
    describe: alt => (picture.alt = alt),
    // Polygons are given in pixels of the original picture.
    outline(polygons, w, h) {
      outline.setAttribute('viewBox', `0 0 ${w} ${h}`)
      outline.replaceChildren(...polygons.map(points => {
        const shape = document.createElementNS('http://www.w3.org/2000/svg', 'polygon')
        shape.setAttribute('points', points.map(p => p.join()).join(' '))
        return shape
      }))
    },
    // Marks every point the segmenter gives more than a half to. Returns the marked share of the picture.
    place(values, side) {
      const c = place.getContext('2d')
      place.width = place.height = side
      const paint = c.createImageData(side, side)
      let marked = 0
      for (let i = 0; i < values.length; i++) {
        if (values[i] <= 0.5) continue
        marked++
        const edge = [i - 2, i + 2, i - 2 * side, i + 2 * side].some(j => !(values[j] > 0.5))
        paint.data.set(edge ? [255, 214, 102, 255] : [255, 138, 0, 190], i * 4)
      }
      c.putImageData(paint, 0, 0)
      place.hidden = !marked
      return marked / values.length
    },
  }
}
