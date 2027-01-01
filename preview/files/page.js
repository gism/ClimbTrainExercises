// The exercise list, the filters and the texts. Used by app/index.html and preview/index.html.
window.startPage = async ({ loadExercises, createPlayer, show, showMistake, setBody }) => {
  const $ = (i) => document.getElementById(i), LEVEL = ['', 'Beginner', 'Intermediate', 'Advanced']
  const el = (tag, text, className) => { const n = document.createElement(tag); if (text != null) n.textContent = text; if (className) n.className = className; return n }
  // The animation shows another grip or equipment, or only a related exercise: somebody has to review it.
  const review = (e) => e.animations.length > 0 && (e.animationMatch === 'close' || e.animationMatch === 'related')
  // One row per filter. `short` is the flag shown next to every exercise in the list, `mark` the one shown only where it applies.
  const FILTERS = [
    { id: 'video', label: 'Video available', short: 'Video', test: (e) => Boolean(e.videoId) },
    { id: 'animation', label: 'Animation available', short: '3D', test: (e) => e.animations.length > 0 },
    { id: 'review', label: 'Animation to review (3D?)', test: review },
    { id: 'app', label: 'Already in the app', mark: 'App', test: (e) => Boolean(e._id) },
    { id: 'marc', label: 'Marc proposal', mark: 'Marc', test: (e) => e.sources.includes('marc') },
    { id: 'talktofit', label: 'TalktoFit library', test: (e) => e.sources.includes('talktofit') },
    { id: 'climbing', label: 'New climbing proposal', test: (e) => e.sources.includes('climbing') },
  ]
  const TEXTS = ['tag', 'description', 'shortDescription', 'notes', 'requirementTags', 'type', 'muscleGroups']

  const { groups, exercises, workbook } = await loadExercises()
  let player = null, problem = ''
  try { player = createPlayer($('c')) } catch (error) { problem = 'This browser cannot show 3D: ' + error.message }
  let now, sex = 'male', shape = 'muscular', which = 0, mistake = null
  const ticks = Object.fromEntries(FILTERS.map((f) => [f.id, { yes: false, no: false }])), opened = new Set()

  // Yes and No both ticked, or neither: the filter is off. All filters together have to match.
  const active = (f) => ticks[f.id].yes !== ticks[f.id].no
  const passes = (f, e) => !active(f) || f.test(e) === ticks[f.id].yes
  const matches = (e, except) => FILTERS.every((f) => f === except || passes(f, e))
  const query = () => $('q').value.trim().toLowerCase()
  const found = (e) => (e.group + ' ' + e.displayName + ' ' + e.aliases).toLowerCase().includes(query())

  const counts = []
  for (const f of FILTERS) {
    const row = el('tr'), name = el('th', f.label); name.scope = 'row'; row.append(name)
    for (const side of ['yes', 'no']) {
      const cell = el('td'), label = el('label'), box = el('input'), n = el('span')
      box.type = 'checkbox'; box.id = `f-${f.id}-${side}`; box.setAttribute('aria-label', `${f.label}: ${side}`)
      box.onchange = () => { ticks[f.id][side] = box.checked; list() }
      label.append(box, n); cell.append(label); row.append(cell); counts.push({ f, side, n, box })
    }
    $('rows').append(row)
  }

  const btn = (t, on, f) => { const b = el('button', t); b.type = 'button'; if (on != null) b.setAttribute('aria-pressed', on); b.onclick = f; return b }
  const flag = (yes, text, title) => { const n = el('span', text, yes ? 'flag' : 'flag no'); n.title = title; return n }
  const toReview = (text) => { const n = el('span', text, 'flag review'); n.title = 'Animation available, to be reviewed: not an exact match'; return n }

  function list() {
    const filtering = Boolean(query()) || FILTERS.some(active), focus = document.activeElement?.dataset?.key
    const hits = exercises.filter((e) => found(e) && matches(e))
    // The number next to a tick: how many exercises it gives together with the other filters.
    for (const { f, side, n } of counts) n.textContent = exercises.filter((e) => found(e) && matches(e, f) && f.test(e) === (side === 'yes')).length
    $('total').replaceChildren(el('b', hits.length), ` of ${exercises.length} exercises`)
    $('clear').hidden = !query() && !counts.some((c) => c.box.checked)
    $('list').replaceChildren()
    $('all').hidden = filtering
    $('all').textContent = opened.size === groups.length ? 'Collapse all groups' : 'Expand all groups'
    for (const g of groups) {
      const m = hits.filter((e) => e.group === g.group).sort((a, b) => a.level - b.level || a.groupOrder - b.groupOrder)
      if (!m.length) continue
      // A search or filter always shows its results. Otherwise a group is open only after a click.
      const isOpen = filtering || opened.has(g.group)
      const h = el('h2'), t = el('button'), name = el('span', g.group)
      if (!isOpen && m.includes(now)) name.className = 'has'
      name.append(el('small', g.category)); t.append(name, el('span', m.length, 'n'))
      t.type = 'button'; t.dataset.key = 'g:' + g.group; t.disabled = filtering; t.setAttribute('aria-expanded', isOpen)
      t.onclick = () => { opened.has(g.group) ? opened.delete(g.group) : opened.add(g.group); list() }
      h.append(t); $('list').append(h)
      if (!isOpen) continue
      const box = el('div', null, 'in'); $('list').append(box)
      for (const e of m) {
        const b = el('button', null, 'ex'); b.type = 'button'; b.dataset.key = 'e:' + e.group + e.displayName; b.append(el('span', e.displayName))
        for (const f of FILTERS) if (f.mark && f.test(e)) { const n = el('span', f.mark, 'flag ' + f.id); n.title = f.label; b.append(n) }
        for (const f of FILTERS) if (f.short) { if (f.id === 'animation' && review(e)) { b.append(toReview('3D?')); continue } const yes = f.test(e); b.append(flag(yes, f.short, `${f.label}: ${yes ? 'yes' : 'no'}`)) }
        b.setAttribute('aria-current', e === now); b.onclick = () => { which = 0; open(e) }; box.append(b)
      }
    }
    if (!hits.length) { const p = el('p', 'No exercises match. Untick a filter or clear them all.'); p.id = 'empty'; $('list').append(p) }
    if (focus) [...$('list').querySelectorAll('button')].find((b) => b.dataset.key === focus)?.focus({ preventScroll: true })
  }

  // The workbook holds descriptions as HTML. Only plain formatting is copied, without attributes.
  const KEEP = new Set(['P', 'STRONG', 'B', 'EM', 'I', 'U', 'UL', 'OL', 'LI', 'BR'])
  function copy(from, to) {
    for (const n of from.childNodes) {
      if (n.nodeType === 3) to.append(n.textContent)
      else if (n.nodeType === 1 && !['SCRIPT', 'STYLE'].includes(n.tagName)) {
        if (!KEEP.has(n.tagName)) { copy(n, to); continue }
        const c = el(n.tagName); copy(n, c); to.append(c)
      }
    }
  }
  function texts(e) {
    $('text').replaceChildren()
    for (const key of TEXTS) {
      const value = e[key], d = el('dd')
      if (value) copy(new DOMParser().parseFromString(value, 'text/html').body, d)
      if (!d.textContent.trim()) { d.textContent = 'Empty'; d.className = 'nil' }
      $('text').append(el('dt', key), d)
    }
  }

  async function open(e) {
    now = e; mistake = null; list()
    const has = e.animations.length > 0
    $('name').textContent = e.displayName; $('meta').textContent = [e.category, e.group, LEVEL[e.level]].filter(Boolean).join(', ')
    $('note').textContent = review(e) ? `The animation is not an exact match: ${e.note}` : e.note
    $('flags').replaceChildren(...FILTERS.filter((f) => f.id !== 'review').map((f) => { if (f.id === 'animation' && review(e)) return toReview('3D? Animation available: to be reviewed'); const yes = f.test(e); return flag(yes, `${f.label}: ${yes ? 'yes' : 'no'}`, '') }))
    if (e.videoId) { const a = el('a', 'Watch the video on YouTube'); a.href = 'https://www.youtube.com/watch?v=' + encodeURIComponent(e.videoId); a.target = '_blank'; a.rel = 'noopener'; $('flags').append(a) }
    texts(e)
    $('stage').className = has ? '' : 'off'; $('c').style.visibility = has ? '' : 'hidden'
    if (!has) player?.pause()
    $('none').textContent = has ? problem : 'No animation for this exercise'; $('none').hidden = has && !problem; bars()
    try { if (has && player) await show(player, e, sex, which) } catch (error) { if (error.name !== 'AbortError') $('note').textContent = error.message }
    bars()
  }
  function bars() {
    const a = now.animations[which]; $('clips').replaceChildren(); $('ctl').replaceChildren(); if (!a || !player) return
    if (now.animations.length > 1) now.animations.forEach((x, i) => $('clips').append(btn(x.clip.replaceAll('-', ' '), i === which, () => { which = i; open(now) })))
    $('ctl').append(btn(sex === 'male' ? 'Show female body' : 'Show male body', null, () => { sex = sex === 'male' ? 'female' : 'male'; open(now) }), btn('Neutral body', shape === 'neutral', () => { shape = shape === 'neutral' ? 'muscular' : 'neutral'; setBody(player, shape); open(now) }))
    if (now.holdFrame != null) return
    $('ctl').append(btn(player.playing ? 'Pause' : 'Play', null, () => { player.playing ? player.pause() : player.play(); bars() }), btn('Half speed', player.speed < 1, () => { player.speed = player.speed < 1 ? 1 : 0.5; bars() }))
    if (now.animationMatch === 'related') return
    $('ctl').append(btn('Good form', !mistake, () => { mistake = null; showMistake(player, a, null); bars() }), ...a.mistakes.map((m) => btn('Mistake: ' + m.label, mistake === m.id, () => { mistake = m.id; showMistake(player, a, m); bars() })))
  }

  $('all').onclick = () => { if (opened.size === groups.length) opened.clear(); else groups.forEach((g) => opened.add(g.group)); list() }
  $('clear').onclick = () => { $('q').value = ''; for (const c of counts) { c.box.checked = false; ticks[c.f.id][c.side] = false } list(); $('q').focus() }
  $('q').oninput = list
  if (workbook) $('source').textContent = 'Exercise texts and flags from ' + workbook
  open(exercises.find((e) => e.displayName === 'Pull-Up') ?? exercises[0])
}
