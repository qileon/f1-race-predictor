(function () {
  'use strict';

  const TEAMS = {
    mercedes: ['Mercedes', '#27f4d2', 'MER'],
    red_bull: ['Red Bull', '#3671c6', 'RBR'],
    ferrari: ['Ferrari', '#e8002d', 'FER'],
    mclaren: ['McLaren', '#ff8000', 'MCL'],
    aston_martin: ['Aston Martin', '#229971', 'AMR'],
    alpine: ['Alpine', '#ff87bc', 'ALP'],
    williams: ['Williams', '#64c4ff', 'WIL'],
    rb: ['RB', '#6692ff', 'RB'],
    sauber: ['Sauber', '#52e252', 'SAU'],
    haas: ['Haas', '#b6babd', 'HAA'],
    cadillac: ['Cadillac', '#d0d4da', 'CAD'],
    audi: ['Audi', '#c9c9c9', 'AUD'],
    alfa: ['Alfa Romeo', '#b22222', 'ALF'],
    alphatauri: ['AlphaTauri', '#5b7fb0', 'AT'],
    toro_rosso: ['Toro Rosso', '#5b7fb0', 'STR'],
    force_india: ['Force India', '#f596c8', 'FI'],
    racing_point: ['Racing Point', '#f596c8', 'RP'],
    renault: ['Renault', '#ffd800', 'REN'],
    lotus_f1: ['Lotus', '#8a6d3b', 'LOT'],
    manor: ['Manor', '#9b3a5a', 'MAN'],
    marussia: ['Marussia', '#9b3a5a', 'MAR'],
    caterham: ['Caterham', '#2f8f5b', 'CAT']
  };
  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const seriesColors = () => [cssVar('--s1'), cssVar('--s2'), cssVar('--s3')];

  // A qualifying lap takes about 90 seconds, so one percent of a lap is about 0.9 seconds.
  const SECONDS_PER_PERCENT = 0.9;

  const view = document.getElementById('view');
  const cache = {};
  let index = null;
  let paceData = null;

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const titleize = (id) => id.split('_').map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
  const team = (id) => { const t = TEAMS[id]; return { name: t ? t[0] : titleize(id), color: t ? t[1] : '#8a8aa0', code: t ? t[2] : id.slice(0, 3).toUpperCase() }; };
  const driver = (id) => (index.drivers[id] || { name: titleize(id), short: titleize(id), number: '' });
  const pct = (p) => (p > 0 && p < 0.01 ? '<1%' : Math.round(p * 100) + '%');
  const carSrc = (teamId) => `img/cars/${TEAMS[teamId] ? teamId : 'default'}.webp`;
  const carIcon = (teamId) => `<img class="car" src="${carSrc(teamId)}" alt="" loading="lazy">`;
  const formatDate = (d) => new Date(d + 'T00:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });

  async function getJson(path) {
    if (!cache[path]) {
      cache[path] = fetch(path, { cache: 'no-cache' }).then((r) => {
        if (!r.ok) throw new Error('Could not load ' + path);
        return r.json();
      });
    }
    return cache[path];
  }

  /* A dropdown whose list scrolls: the native list of a select cannot be limited in height. */
  function select(id, options, value, label) {
    const current = options.find((o) => String(o.value) === String(value)) || options[0];
    const items = options.map((o) => `<li role="option" tabindex="-1" data-value="${esc(o.value)}"${String(o.value) === String(current.value) ? ' aria-selected="true"' : ''}>${esc(o.label)}</li>`).join('');
    return `<div class="dd" id="${id}" data-value="${esc(current.value)}">
      <button type="button" class="dd-btn" aria-haspopup="listbox" aria-expanded="false" aria-label="${esc(label)}">${esc(current.label)}</button>
      <ul class="dd-list" role="listbox" aria-label="${esc(label)}" hidden>${items}</ul></div>`;
  }

  function closeDropdowns(except) {
    document.querySelectorAll('.dd').forEach((dd) => {
      if (dd === except) return;
      dd.querySelector('.dd-list').hidden = true;
      dd.querySelector('.dd-btn').setAttribute('aria-expanded', 'false');
    });
  }

  function chooseOption(dd, li) {
    dd.value = li.dataset.value;
    dd.dataset.value = li.dataset.value;
    dd.querySelector('.dd-btn').textContent = li.textContent;
    dd.querySelectorAll('li').forEach((x) => x.toggleAttribute('aria-selected', x === li));
    closeDropdowns();
    dd.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function openDropdown(dd) {
    closeDropdowns(dd);
    const list = dd.querySelector('.dd-list');
    list.hidden = false;
    dd.querySelector('.dd-btn').setAttribute('aria-expanded', 'true');
    const selected = list.querySelector('[aria-selected]') || list.firstElementChild;
    list.scrollTop = 0;
    if (selected) selected.focus({ preventScroll: true });
  }

  document.addEventListener('click', (e) => {
    const dd = e.target.closest('.dd');
    if (!dd) { closeDropdowns(); return; }
    const li = e.target.closest('li');
    if (li) { chooseOption(dd, li); return; }
    if (dd.querySelector('.dd-list').hidden) openDropdown(dd); else closeDropdowns();
  });
  document.addEventListener('keydown', (e) => {
    const dd = e.target.closest && e.target.closest('.dd');
    if (!dd) return;
    const list = dd.querySelector('.dd-list');
    if (e.key === 'Escape') { closeDropdowns(); dd.querySelector('.dd-btn').focus(); return; }
    if (list.hidden) { if (e.key === 'ArrowDown') { e.preventDefault(); openDropdown(dd); } return; }
    const items = [...list.querySelectorAll('li')];
    const at = items.indexOf(document.activeElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); (items[at + 1] || items[0]).focus(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); (items[at - 1] || items[items.length - 1]).focus(); }
    else if ((e.key === 'Enter' || e.key === ' ') && at >= 0) { e.preventDefault(); chooseOption(dd, items[at]); dd.querySelector('.dd-btn').focus(); }
  });

  /* ---------- line chart ---------- */
  function lineChart(opts) {
    const w = 520, h = 240, m = { l: 40, r: 14, t: 12, b: 28 };
    const iw = w - m.l - m.r, ih = h - m.t - m.b;
    const n = opts.labels.length;
    const x = (i) => m.l + (n === 1 ? iw / 2 : (iw * i) / (n - 1));
    const y = (v) => m.t + ih - (v / opts.yMax) * ih;
    let svg = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(opts.aria)}">`;
    opts.ticks.forEach((t) => {
      svg += `<line class="grid-line" x1="${m.l}" x2="${w - m.r}" y1="${y(t)}" y2="${y(t)}"/><text x="${m.l - 6}" y="${y(t) + 4}" text-anchor="end">${esc(opts.fmt(t))}</text>`;
    });
    const step = Math.max(1, Math.ceil(n / 9));
    opts.labels.forEach((l, i) => {
      // the last label is always shown, so a regular one too close to it is skipped
      if (i === n - 1 || (i % step === 0 && n - 1 - i >= step)) svg += `<text x="${x(i)}" y="${h - 8}" text-anchor="middle">${esc(l)}</text>`;
    });
    opts.series.forEach((s) => {
      let d = '';
      let pen = false;
      s.values.forEach((v, i) => {
        if (v == null) { pen = false; return; }
        d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)} `;
        pen = true;
      });
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>`;
      s.values.forEach((v, i) => {
        if (v != null) svg += `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="3.2" fill="${s.color}"><title>${esc(s.name)}, ${esc(opts.labels[i])}: ${esc(opts.fmt(v))}</title></circle>`;
      });
    });
    svg += '</svg>';
    const legend = opts.series.map((s) => `<span><span class="dot" style="background:${s.color}"></span>${esc(s.name)}</span>`).join('');
    return svg + `<div class="chart-legend">${legend}</div>`;
  }

  /* ---------- forecast against the result ---------- */
  const ordinal = (n) => n + (n % 100 >= 11 && n % 100 <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th'));
  const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const sentence = (text) => text.charAt(0).toUpperCase() + text.slice(1);

  /* What is on record for one driver, as tags. These are facts about the race, not proven causes. */
  function whatHappened(r) {
    const tags = [];
    if (r.out === 'Disqualified' || r.out === 'Did not start') {
      tags.push({ kind: 'out', label: r.out });
    } else if (r.out) {
      const when = r.out_lap === undefined ? '' : (r.out_lap === 0 ? 'lap 1' : `after ${plural(r.out_lap, 'lap')}`);
      const why = r.out === 'Retired' ? '' : r.out.toLowerCase();
      tags.push({ kind: 'out', label: 'Retired', detail: [when, why].filter(Boolean).join(', ') });
    }
    (r.penalties || []).forEach((text) => {
      const [what, why] = text.split(': ');
      tags.push({ kind: 'pen', label: sentence(what), detail: why || '' });
    });
    if (r.grid === 0) tags.push({ kind: 'grid', label: 'Pit lane start' });
    else if (r.quali !== undefined && r.grid - r.quali >= 3) tags.push({ kind: 'grid', label: 'Grid drop', detail: `qualified ${ordinal(r.quali)}, started ${ordinal(r.grid)}` });
    return tags;
  }
  const tagHtml = (t) => `<span class="tag tag-${t.kind}"><b>${esc(t.label)}</b>${t.detail ? `<span>${esc(t.detail)}</span>` : ''}</span>`;

  function scoreSummary(race, ordered, season) {
    const surname = (id) => driver(id).short.replace(/^[A-Z]\.\s*/, '');
    const favourite = ordered.reduce((a, b) => (b.p_win > a.p_win ? b : a));
    const hits = (key, size) => [...race.drivers].sort((a, b) => b[key] - a[key]).slice(0, size).filter((r) => r.finish <= size).length;
    const stat = (label, value, detail) => `<div class="score"><span class="score-label">${label}</span><strong>${value}</strong><span>${detail}</span></div>`;
    const stats = [
      stat('Our pick to win', esc(surname(favourite.id)), `${pct(favourite.p_win)} chance, ${favourite.finish === 1 ? 'and won' : `finished ${ordinal(favourite.finish)}`}`),
      stat('Podium', `${hits('p_podium', 3)} of 3`, 'of our top three finished on it'),
      stat('Top 10', `${hits('p_top10', 10)} of 10`, 'of our ten finished in the points')
    ].join('');
    const e = race.events;
    const retired = race.drivers.filter((r) => r.out && r.out !== 'Disqualified' && r.out !== 'Did not start').length;
    const chips = [plural(retired, 'retirement')];
    if (e) {
      chips.push(e.safety_car ? plural(e.safety_car, 'safety car') : 'No safety car');
      if (e.virtual_safety_car) chips.push(plural(e.virtual_safety_car, 'virtual safety car'));
      if (e.red_flag) chips.push(plural(e.red_flag, 'red flag'));
      chips.push(e.rain ? 'Rain' : 'Dry');
    }
    return `<section class="summary"><div class="scores">${stats}</div>
      <div class="chips"><span class="chips-label">In the race</span>${chips.map((c) => `<span>${c}</span>`).join('')}</div></section>`;
  }

  const TYRES = { S: 'Soft', M: 'Medium', H: 'Hard', I: 'Intermediate', W: 'Wet', '?': 'Unknown' };
  const tyreList = (stints) => `<span class="tyres">${stints.map((t) => {
    const laps = t.from && t.to ? (t.from === t.to ? `lap ${t.from}` : `laps ${t.from} to ${t.to}`) : '';
    return `<span class="tyre t-${t.c === '?' ? 'U' : t.c}" title="${TYRES[t.c] || 'Unknown'}${laps ? ', ' + laps : ''}">${esc(t.c)}</span>`;
  }).join('')}</span>`;

  /* The real result, with where the forecast put each driver and what is on record. */
  function resultTable(race, ordered, season) {
    const expected = new Map(ordered.map((r, i) => [r.id, i + 1]));
    const hasTyres = race.drivers.some((r) => r.tyres && r.tyres.length);
    const byFinish = [...race.drivers].sort((a, b) => a.finish - b.finish);
    const maxWin = Math.max(...race.drivers.map((r) => r.p_win));
    const rows = byFinish.map((r, i) => {
      const exp = expected.get(r.id);
      const change = exp - r.finish;
      const facts = whatHappened(r);
      const note = facts.length ? `<div class="tags">${facts.map(tagHtml).join('')}</div>`
        : (Math.abs(change) >= 3 ? '<div class="tags"><span class="tag tag-none" title="Nothing about this driver is on record for this race">Nothing on record</span></div>' : '');
      const changeHtml = change === 0 ? '<span class="muted">=</span>' : `<span class="${change > 0 ? 'better' : 'worse'}">${change > 0 ? '▲' : '▼'} ${Math.abs(change)}</span>`;
      const bar = `<div class="winbar"><div class="winbar-track"><div class="winbar-fill" style="width:${maxWin ? (r.p_win / maxWin) * 100 : 0}%;background:${team(r.team).color}"></div></div><span>${pct(r.p_win)}</span></div>`;
      return `<tr class="${i >= 10 ? 'extra' : ''}"${i >= 10 ? ' hidden' : ''}>
        <td class="rank">${r.finish}</td>
        <td class="driver"><div class="driver-cell"><span class="team-bar" style="background:${team(r.team).color}"></span><div><span class="driver-name full-name">${esc(driver(r.id).name)}</span><span class="driver-name short-name">${esc(driver(r.id).short)}</span>${note || (hasTyres && r.tyres) ? `<div class="happened-inline">${hasTyres && r.tyres ? tyreList(r.tyres) : ''}${note}</div>` : ''}</div></div></td>
        <td class="team-col">${esc(team(r.team).name)}</td>
        <td class="num mid hide-mobile muted">${r.grid ? 'P' + r.grid : 'Pit lane'}</td>
        <td class="num mid">${ordinal(exp)}</td>
        <td class="num mid change">${changeHtml}</td>
        <td class="win-col hide-mobile">${bar}</td>
        ${hasTyres ? `<td class="story hide-mobile">${r.tyres ? tyreList(r.tyres) : ''}</td>` : ''}
        <td class="happened hide-mobile${hasTyres ? '' : ' story'}">${note}</td></tr>`;
    }).join('');
    const caveat = race.events
      ? 'What happened lists what is on record: retirements, penalties and grid drops. It does not prove why a forecast missed; strategy and tyre wear are not in the data.'
      : `Safety cars, penalties and weather are on record from 2023 on, so only retirements and grid drops are shown for ${season}.`;
    return `<section class="block">
      <h2>Result next to the forecast</h2>
      <p class="sub">The real finishing order. Expected is where the forecast placed each driver before the race; the arrow shows how many places they gained or lost against it.</p>
      <div class="table-wrap"><table class="predictions results"><thead><tr><th>Pos</th><th>Driver</th><th class="team-col">Team</th><th class="num mid hide-mobile">Started</th><th class="num mid">Expected</th><th class="num mid">Change</th><th class="hide-mobile">Win chance</th>${hasTyres ? '<th class="story hide-mobile">Tyres<small>in order used</small></th>' : ''}<th class="hide-mobile${hasTyres ? '' : ' story'}">What happened</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
      ${race.drivers.length > 10 ? `<button class="show-all" id="showAll" type="button">Show all ${race.drivers.length} drivers</button>` : ''}
      ${hasTyres ? '<p class="note tyre-key"><span class="tyre t-S">S</span> soft <span class="tyre t-M">M</span> medium <span class="tyre t-H">H</span> hard <span class="tyre t-I">I</span> intermediate <span class="tyre t-W">W</span> wet. Point at a tyre to see its laps.</p>' : ''}
      <p class="note">${caveat}</p>
    </section>`;
  }

  /* ---------- race page ---------- */
  function stageTabs(season, round, active, hasQualifying) {
    if (!hasQualifying) return '';
    const tab = (id, label, href) => `<a href="${href}" class="${active === id ? 'active' : ''}">${label}</a>`;
    return `<nav class="stage-tabs" aria-label="Forecast stage">${tab('qualifying', 'Qualifying forecast', `#/race/${season}/${round}/qualifying`)}${tab('race', 'Race forecast', `#/race/${season}/${round}`)}</nav>`;
  }

  function bindPickers(season) {
    document.getElementById('season').addEventListener('change', (e) => { location.hash = `#/race/${e.target.value}/1`; });
    document.getElementById('round').addEventListener('change', (e) => { location.hash = `#/race/${season}/${e.target.value}`; });
  }

  function renderQualifying(season, round, race, meta, calendar, seasons) {
    const drivers = race.qualifying;
    const decided = !race.qualifying_upcoming;
    const surname = (id) => driver(id).short.replace(/^[A-Z]\.\s*/, '');
    const named = (r) => `<mark class="team" style="--team:${team(r.team).color}">${esc(surname(r.id))}</mark>`;
    const byPole = [...drivers].sort((a, b) => b.p_win - a.p_win);
    const top = byPole[0];
    const poleSitter = drivers.find((r) => r.actual === 1);
    const practiceBest = drivers.filter((r) => r.practice_gap !== null).length;
    let leadText;
    if (decided && poleSitter) {
      leadText = `${named(poleSitter)} took pole${poleSitter.id === top.id ? ', as the forecast expected' : `, with a ${pct(poleSitter.p_win)} chance beforehand. The favourite was ${esc(surname(top.id))} with ${pct(top.p_win)}`}.`;
    } else {
      leadText = `${named(top)} is the favourite for pole, with a ${pct(top.p_win)} chance.`;
    }
    const leadSmall = practiceBest ? 'Forecast made after practice, before qualifying.' : 'No practice data for this weekend, so the forecast uses the earlier races only.';
    const maxPole = Math.max(...drivers.map((r) => r.p_win));
    const rowHtml = (r, i) => {
      const bar = `<div class="winbar"><div class="winbar-track"><div class="winbar-fill" style="width:${maxPole ? (r.p_win / maxPole) * 100 : 0}%;background:${team(r.team).color}"></div></div><span>${pct(r.p_win)}</span></div>`;
      const gap = r.practice_gap === null ? '–' : (r.practice_gap === 0 ? 'Fastest' : `+${r.practice_gap.toFixed(2)}%`);
      return `<tr class="${i >= 10 ? 'extra' : ''}"${i >= 10 ? ' hidden' : ''}>
        <td class="rank">${i + 1}</td>
        <td class="driver"><div class="driver-cell"><span class="team-bar" style="background:${team(r.team).color}"></span><span class="driver-name full-name">${esc(driver(r.id).name)}</span><span class="driver-name short-name">${esc(driver(r.id).short)}</span></div></td>
        <td class="team-col">${esc(team(r.team).name)}</td>
        <td class="num muted">${gap}</td>
        <td class="win-col">${bar}</td>
        <td class="num hide-mobile">${pct(r.p_podium)}</td>
        <td class="num hide-mobile">${pct(r.p_top10)}</td>
        ${decided ? `<td class="num result-col">${r.actual === null ? '–' : 'P' + r.actual}</td>` : ''}</tr>`;
    };
    const raceOptions = calendar.map((r) => ({ value: r.round, label: `R${r.round} ${r.name.replace(' Grand Prix', '')}` }));
    view.innerHTML = `
      <section class="race-head">
        <div class="controls">${select('season', seasons.map((s) => ({ value: s, label: s + ' season' })), season, 'Season')}${select('round', raceOptions, round, 'Race')}</div>
        <div class="meta-line"><b>Round ${meta.round}</b> · ${esc(meta.circuit)}, ${esc(meta.locality)}, ${esc(meta.country)} · ${esc(formatDate(meta.date))}</div>
        <h1>${esc(meta.name)}</h1>
        ${stageTabs(season, round, 'qualifying', true)}
        <p class="status-line">${decided ? 'Forecast made before qualifying, shown next to the result.' : 'Forecast made after practice. Qualifying has not been run yet.'}</p>
      </section>
      <section class="lead">
        <div><p>${leadText}</p><small>${leadSmall}</small></div>
        <img class="lead-car" src="${carSrc(top.team)}" alt="">
      </section>
      <section class="block">
        <h2>Predicted qualifying</h2>
        <p class="sub">Where each driver is expected to qualify. The three percentages are the chance of pole, of a place in the front three and of a place in the top 10.</p>
        <div class="table-wrap"><table class="predictions"><thead><tr><th>Pos</th><th>Driver</th><th class="team-col">Team</th><th class="num"><span class="full-name">Practice</span><span class="short-name">FP</span><small><span class="full-name">gap to best</span><span class="short-name">gap</span></small></th><th>Pole<small>chance</small></th><th class="num hide-mobile">Front 3<small>chance</small></th><th class="num hide-mobile">Top 10<small>chance</small></th>${decided ? '<th class="num"><span class="full-name">Qualified</span><span class="short-name">Actual</span><small class="full-name">actual</small></th>' : ''}</tr></thead>
        <tbody>${drivers.map(rowHtml).join('')}</tbody></table></div>
        ${drivers.length > 10 ? `<button class="show-all" id="showAll" type="button">Show all ${drivers.length} drivers</button>` : ''}
        <p class="note">Practice gap is each driver's best practice lap compared with the quickest lap of the same session. It is one of the inputs, next to the results of earlier races.</p>
      </section>`;
    bindPickers(season);
    const showAll = document.getElementById('showAll');
    if (showAll) {
      showAll.addEventListener('click', () => {
        const hidden = view.querySelectorAll('tr.extra');
        const opening = hidden[0].hasAttribute('hidden');
        hidden.forEach((tr) => { if (opening) tr.removeAttribute('hidden'); else tr.setAttribute('hidden', ''); });
        showAll.textContent = opening ? 'Show top 10 only' : `Show all ${drivers.length} drivers`;
      });
    }
  }

  async function renderRace(season, round, stage) {
    const seasons = index.test_seasons;
    if (!seasons.includes(season)) season = seasons[seasons.length - 1];
    const calendar = index.races[season];
    if (!calendar.some((r) => r.round === round)) round = calendar[calendar.length - 1].round;
    const seasonData = await getJson(`data/races/${season}.json`);
    const race = seasonData.races.find((r) => r.round === round);
    const meta = calendar.find((r) => r.round === round);
    const top = race.drivers[0];
    const finished = !race.upcoming;
    if (stage === 'qualifying' && race.qualifying) { renderQualifying(season, round, race, meta, calendar, seasons); return; }

    const shares = {};
    let totalPoints = 0;
    race.drivers.forEach((r) => { shares[r.team] = (shares[r.team] || 0) + r.expected_points; totalPoints += r.expected_points; });
    const teamShares = Object.entries(shares).map(([id, v]) => ({ id, share: totalPoints ? v / totalPoints : 0 })).sort((a, b) => b.share - a.share);

    const ordered = [...race.drivers].sort((x, y) => x.expected_finish - y.expected_finish || y.p_win - x.p_win);
    const maxWin = Math.max(...race.drivers.map((r) => r.p_win));
    const rowHtml = (r, i) => {
      const d = driver(r.id);
      const winBar = `<div class="winbar"><div class="winbar-track"><div class="winbar-fill" style="width:${maxWin ? (r.p_win / maxWin) * 100 : 0}%;background:${team(r.team).color}"></div></div><span>${pct(r.p_win)}</span></div>`;
      return `<tr class="${i >= 10 ? 'extra' : ''}"${i >= 10 ? ' hidden' : ''}>
        <td class="rank">${i + 1}</td>
        <td class="driver"><div class="driver-cell"><span class="team-bar" style="background:${team(r.team).color}"></span><span class="driver-name full-name">${esc(driver(r.id).name)}</span><span class="driver-name short-name">${esc(driver(r.id).short)}</span></div></td>
        <td class="team-col">${esc(team(r.team).name)}</td>
        <td class="num">P${r.grid}</td>
        <td class="win-col">${winBar}</td>
        <td class="num">${pct(r.p_podium)}</td>
        <td class="num">${pct(r.p_top10)}</td>
</tr>`;
    };

    const winners = (index.circuit_winners[meta.circuit_id] || []).filter((w) => w.season < season).slice(0, 5);
    const winnersHtml = winners.length
      ? `<ul class="winners">${winners.map((w) => `<li><span>${w.season}</span><span>${esc(driver(w.driver).short)}</span></li>`).join('')}</ul>`
      : '<p class="sub" style="margin:0">No earlier race at this circuit in the data.</p>';

    const teamRows = teamShares.slice(0, 8);
    const maxShare = teamRows[0] ? teamRows[0].share : 1;
    const teamHtml = teamRows.map((t) => `<div class="row"><div class="label">${carIcon(t.id)}<span>${esc(team(t.id).name)}</span></div>
      <div class="track"><div class="fill" style="width:${(t.share / maxShare) * 100}%;background:${team(t.id).color}"></div></div>
      <div class="value">${(t.share * 100).toFixed(1)}%</div></div>`).join('');

    const upTo = seasonData.races.filter((r) => r.round <= round);
    const series = race.drivers.slice(0, 3).map((r, i) => ({
      name: driver(r.id).short,
      color: seriesColors()[i],
      values: upTo.map((x) => { const f = x.drivers.find((y) => y.id === r.id); return f ? f.p_top10 : null; })
    }));
    const chart = lineChart({
      labels: upTo.map((r) => 'R' + r.round), series, yMax: 1, ticks: [0, 0.25, 0.5, 0.75, 1],
      fmt: (v) => Math.round(v * 100) + '%', aria: 'Chance of a top 10 finish over the season for the three favourites'
    });

    const surname = (id) => driver(id).short.replace(/^[A-Z]\.\s*/, '');
    const named = (r) => `<mark class="team" style="--team:${team(r.team).color}">${esc(surname(r.id))}</mark>`;
    const podiumNames = [...race.drivers].sort((a, b) => b.p_podium - a.p_podium).slice(0, 3).map((r) => surname(r.id));
    const pole = race.drivers.find((r) => r.grid === 1) || top;
    const winner = race.drivers.find((r) => r.finish === 1);
    let leadText;
    if (finished && winner) {
      leadText = `${named(winner)} won, with a ${pct(winner.p_win)} chance beforehand. ${winner.id === top.id ? 'The favourite delivered.' : `The favourite, ${esc(surname(top.id))}, had ${pct(top.p_win)} and finished P${top.finish}.`}`;
    } else {
      leadText = `${named(top)} is the favourite, with a ${pct(top.p_win)} chance to win. ${pole.id === top.id ? 'They start from pole.' : `${named(pole)} starts from pole but has ${pct(pole.p_win)}.`}`;
    }
    const leadSmall = `Most likely podium: ${podiumNames.map(esc).join(', ')}.`;

    const raceOptions = calendar.map((r) => ({ value: r.round, label: `R${r.round} ${r.name.replace(' Grand Prix', '')}` }));
    view.innerHTML = `
      <section class="race-head">
        <div class="controls">${select('season', seasons.map((s) => ({ value: s, label: s + ' season' })), season, 'Season')}${select('round', raceOptions, round, 'Race')}</div>
        <div class="meta-line"><b>Round ${meta.round}</b> · ${esc(meta.circuit)}, ${esc(meta.locality)}, ${esc(meta.country)} · ${esc(formatDate(meta.date))}</div>
        <h1>${esc(meta.name)}</h1>
        ${stageTabs(season, round, 'race', !!race.qualifying)}
        <p class="status-line">${finished ? 'Forecast made before the race, shown next to the result.' : 'Forecast made after qualifying. The race has not been run yet.'}</p>
      </section>
      <section class="lead">
        <div><p>${leadText}</p><small>${leadSmall}</small></div>
        <img class="lead-car" src="${carSrc(top.team)}" alt="">
      </section>
      ${finished && winner ? scoreSummary(race, ordered, season) + resultTable(race, ordered, season) : `
      <section class="block">
        <h2>Predicted result</h2>
        <p class="sub">Where each driver is expected to finish. The three percentages are the chance of a win, of a podium (top 3) and of scoring points (top 10).</p>
        <div class="table-wrap"><table class="predictions"><thead><tr><th>Pos</th><th>Driver</th><th class="team-col">Team</th><th class="num">Starts<small>from</small></th><th>Win<small>chance</small></th><th class="num">Podium<small>top 3</small></th><th class="num">Points<small>top 10</small></th></tr></thead>
        <tbody>${ordered.map(rowHtml).join('')}</tbody></table></div>
        <p class="note">The grid is the qualifying order. Penalties are not known yet and are not included.</p>
        ${race.drivers.length > 10 ? `<button class="show-all" id="showAll" type="button">Show all ${race.drivers.length} drivers</button>` : ''}
      </section>`}
      <div class="below-grid">
        <section class="block"><h2>Teams</h2><p class="sub">Share of the points this race ${finished ? 'was' : 'is'} expected to give.</p><div class="rows">${teamHtml}</div></section>
        <section class="block"><h2>Season so far</h2><p class="sub">Top 10 chance of the three favourites, race by race.</p>${chart}</section>
        <section class="block"><h2>Earlier winners here</h2>${winnersHtml}</section>
      </div>`;

    bindPickers(season);
    const showAll = document.getElementById('showAll');
    if (showAll) {
      showAll.addEventListener('click', () => {
        const hidden = view.querySelectorAll('tr.extra');
        const opening = hidden[0].hasAttribute('hidden');
        hidden.forEach((tr) => { if (opening) tr.removeAttribute('hidden'); else tr.setAttribute('hidden', ''); });
        showAll.textContent = opening ? 'Show top 10 only' : `Show all ${race.drivers.length} drivers`;
      });
    }
  }

  /* ---------- car pace page ---------- */
  /* Rank of every team's car in qualifying at every race: a grid, 1 = quickest. */
  function rankTable(races, season, selected) {
    const ids = [...new Set(races.flatMap((r) => r.teams.map((t) => t.team)))];
    const ranksOf = (id) => races.map((r) => { const t = r.teams.find((q) => q.team === id); return t ? t.rank : null; });
    const mean = (xs) => { const v = xs.filter((x) => x !== null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : 99; };
    const ordered = ids.map((id) => ({ id, ranks: ranksOf(id) })).sort((x, y) => mean(x.ranks) - mean(y.ranks));
    const rows = Math.max(...races.map((r) => r.teams.length));
    const light = document.documentElement.dataset.theme === 'light';
    const cell = (rank, r, id) => {
      if (rank === null) return '<td></td>';
      const hue = Math.round(135 * (1 - (rank - 1) / Math.max(rows - 1, 1)));
      return `<td class="${r.round === selected ? 'on' : ''}" style="background:hsl(${hue} 68% ${light ? 56 : 36}%);color:${light && hue > 40 && hue < 110 ? '#14141a' : '#fff'}" title="${esc(team(id).name)}, ${esc(r.name.replace(' Grand Prix', ''))}: P${rank}">${rank}</td>`;
    };
    // wide screens: one row per team, one column per race
    const head = races.map((r) => `<th class="${r.round === selected ? 'on' : ''}"><a href="#/pace/${season}/${r.round}" title="${esc(r.name)}, ${esc(formatDate(r.date))}">${r.round}</a></th>`).join('');
    const body = ordered.map((row) => `<tr><th scope="row"><span class="team-bar" style="background:${team(row.id).color}"></span>${esc(team(row.id).name)}</th>${row.ranks.map((rank, i) => cell(rank, races[i], row.id)).join('')}</tr>`).join('');
    // phones: one row per race, one column per team, so nothing scrolls sideways
    const places = Object.fromEntries((index.races[season] || []).map((r) => [r.round, r.locality]));
    const tallHead = ordered.map((row) => `<th title="${esc(team(row.id).name)}"><span class="code">${esc(team(row.id).code)}</span><span class="code-bar" style="background:${team(row.id).color}"></span></th>`).join('');
    const tallBody = races.map((r, i) => `<tr><th scope="row" class="${r.round === selected ? 'on' : ''}"><a href="#/pace/${season}/${r.round}"><b>${r.round}</b> ${esc(places[r.round] || r.name.replace(' Grand Prix', ''))}</a></th>${ordered.map((row) => cell(row.ranks[i], r, row.id)).join('')}</tr>`).join('');
    return `<div class="table-wrap rank-wide"><table class="rank-grid"><thead><tr><th></th>${head}</tr></thead><tbody>${body}</tbody></table></div>
      <div class="rank-tall"><table class="rank-tall-grid"><thead><tr><th></th>${tallHead}</tr></thead><tbody>${tallBody}</tbody></table></div>`;
  }


  async function renderPace(season, roundValue) {
    paceData = paceData || (await getJson('data/pace.json'));
    const byRace = await getJson('data/pace-by-race.json');
    const seasons = [...new Set([...Object.keys(paceData.car), ...Object.keys(byRace)].map(Number))].sort((a, b) => a - b);
    if (!seasons.includes(season)) season = seasons[seasons.length - 1];
    const races = byRace[season] || [];
    const picked = roundValue && races.some((r) => r.round === Number(roundValue)) ? Number(roundValue) : null;
    // a season that has just started has races but no season estimate yet
    const round = picked === null && !paceData.car[season] && races.length ? races[races.length - 1].round : picked;
    const raceDay = round === null ? null : races.find((r) => r.round === round);
    const shortDate = (d) => new Date(d + 'T00:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });

    let carRows, carHeading, carSub;
    if (raceDay) {
      const maxGap = Math.max(...raceDay.teams.map((t) => t.gap)) || 1;
      carHeading = `Cars at the ${esc(raceDay.name.replace(' Grand Prix', ''))} Grand Prix`;
      carSub = `${esc(formatDate(raceDay.date))}. How many seconds slower than the quickest car in qualifying that weekend. Short bar is good.`;
      carRows = raceDay.teams.map((t) => {
        const gap = t.gap * SECONDS_PER_PERCENT;
        return `<div class="row ranked" title="${esc(team(t.team).name)}: ${gap.toFixed(2)} s behind the quickest car">
          <span class="rank-no">${t.rank}</span>
          <div class="label">${carIcon(t.team)}<span>${esc(team(t.team).name)}</span></div>
          <div class="track"><div class="fill" style="width:${Math.max((t.gap / maxGap) * 100, 1)}%;background:${team(t.team).color}"></div></div>
          <div class="value">${gap < 0.005 ? 'Quickest' : '+' + gap.toFixed(2) + ' s'}</div></div>`;
      }).join('');
    } else {
      const cars = paceData.car[season];
      const maxCar = Math.max(...cars.map((c) => c.gap)) || 1;
      carHeading = 'Cars, whole season';
      carSub = 'How many seconds slower than the best car over one qualifying lap, over the whole season. Short bar is good.';
      carRows = cars.map((c, i) => {
        const gap = c.gap * SECONDS_PER_PERCENT;
        const range = `${(c.low * SECONDS_PER_PERCENT).toFixed(2)} to ${(c.high * SECONDS_PER_PERCENT).toFixed(2)} s`;
        return `<div class="row ranked" title="Best estimate ${gap.toFixed(2)} s, probably between ${range}">
          <span class="rank-no">${i + 1}</span>
          <div class="label">${carIcon(c.team)}<span>${esc(team(c.team).name)}</span></div>
          <div class="track"><div class="fill" style="width:${Math.max((c.gap / maxCar) * 100, 1)}%;background:${team(c.team).color}"></div></div>
          <div class="value">${gap < 0.015 ? 'Best' : '+' + gap.toFixed(2) + ' s'}</div></div>`;
      }).join('');
    }

    const drivers = raceDay ? [] : paceData.driver[season] || [];
    const span = Math.max(1e-9, ...drivers.map((d) => Math.abs(d.advantage))) * 1.1;
    const driverRows = drivers.map((d) => {
      const seconds = d.advantage * SECONDS_PER_PERCENT;
      const width = (Math.abs(d.advantage) / span) * 50;
      const range = `${(d.low * SECONDS_PER_PERCENT).toFixed(2)} to ${(d.high * SECONDS_PER_PERCENT).toFixed(2)} s`;
      const leftPct = d.advantage >= 0 ? 50 : 50 - width;
      return `<div class="row" title="Best estimate ${seconds.toFixed(2)} s, probably between ${range}">
        <div class="label"><span>${esc(driver(d.driver).short)}</span></div>
        <div class="track"><div class="fill" style="left:${leftPct}%;width:${width}%;background:${d.advantage >= 0 ? 'var(--text)' : 'var(--accent)'}"></div><div class="zero-line" style="left:50%"></div></div>
        <div class="value">${seconds >= 0 ? '+' : '−'}${Math.abs(seconds).toFixed(2)} s</div></div>`;
    }).join('');

    const roundOptions = [...(paceData.car[season] ? [{ value: 'season', label: 'Whole season' }] : []), ...races.map((r) => ({ value: r.round, label: `R${r.round} ${r.name.replace(' Grand Prix', '')} · ${shortDate(r.date)}` }))];
    view.innerHTML = `
      <section class="hero"><div><div class="controls">${select('season', seasons.map((s) => ({ value: s, label: s + ' season' })), season, 'Season')}${races.length ? select('round', roundOptions, round === null ? 'season' : round, 'Race') : ''}</div>
        <h1>Fastest cars</h1>
        <div class="hero-meta"><span>Which team has the quickest car, race by race and over the season. Based on qualifying.</span></div></div></section>
      <div class="grid pace-grid${drivers.length ? '' : ' single'}">
        ${races.length ? `<section class="card wide"><h2>Rank, race by race</h2><p class="sub">Where each car ranked in qualifying at every race. Green is quick, red is slow. Click or tap a race to open it.</p>${rankTable(races, season, round)}</section>` : ''}
        <section class="card"><h2>${carHeading}</h2><p class="sub">${carSub}</p><div class="rows">${carRows}</div>
          ${raceDay ? '' : '<p class="note">These are estimates, off by a few tenths of a second. Hover a row to see the likely range.</p>'}</section>
        ${drivers.length ? `<section class="card"><h2>Drivers against their own car</h2><p class="sub">How many seconds quicker or slower than an average driver in the same car, over one lap, over the whole season.</p>
          <div class="axis-hint"><span>Slower than the car</span><span>Quicker than the car</span></div><div class="rows">${driverRows}</div></section>` : ''}
      </div>`;
    document.getElementById('season').addEventListener('change', (e) => { location.hash = `#/pace/${e.target.value}`; });
    const roundPicker = document.getElementById('round');
    if (roundPicker) roundPicker.addEventListener('change', (e) => { location.hash = e.target.value === 'season' ? `#/pace/${season}` : `#/pace/${season}/${e.target.value}`; });
  }

  async function renderSpread() {
    paceData = paceData || (await getJson('data/pace.json'));
    const rows = paceData.spread;
    const chart = lineChart({
      labels: rows.map((r) => String(r.season)),
      series: [
        { name: 'Cars (spread between teams)', color: seriesColors()[0], values: rows.map((r) => r.car * SECONDS_PER_PERCENT) },
        { name: 'Drivers (spread between drivers)', color: seriesColors()[1], values: rows.map((r) => r.driver * SECONDS_PER_PERCENT) }
      ],
      yMax: 1.4,
      ticks: [0, 0.4, 0.8, 1.2], fmt: (v) => v.toFixed(1) + ' s', aria: 'How far apart the cars and the drivers are, in seconds per lap, per season'
    });
    const first = rows[0], low = rows.reduce((a, b) => (b.car / b.driver < a.car / a.driver ? b : a));
    const table = rows.map((r) => `<tr><td>${r.season}</td><td>${(r.car * SECONDS_PER_PERCENT).toFixed(2)} s</td><td>${(r.driver * SECONDS_PER_PERCENT).toFixed(2)} s</td><td>${(r.car / r.driver).toFixed(1)}×</td></tr>`).join('');
    view.innerHTML = `
      <section class="hero"><div><h1>Car or driver?</h1>
        <div class="hero-meta"><span>How much of the qualifying pace comes from the car and how much from the driver</span></div></div></section>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(340px,1fr))">
        <section class="card"><h2>How big the differences are</h2><p class="sub">Typical difference in speed between teams (cars) and between drivers, in seconds per lap. A higher line means bigger differences.</p>${chart}</section>
        <section class="card"><h2>Cars compared with drivers</h2>
          <p class="sub">In ${first.season} the cars differed ${(first.car / first.driver).toFixed(1)} times more than the drivers; in ${low.season}, when the field was tightest, ${(low.car / low.driver).toFixed(1)} times.</p>
          <table class="ratio-table"><thead><tr><th>Season</th><th>Cars</th><th>Drivers</th><th>Cars vs drivers</th></tr></thead><tbody>${table}</tbody></table></section>
      </div>`;
  }

  /* ---------- router ---------- */
  function setActive(route) {
    document.querySelectorAll('#nav a').forEach((a) => a.classList.toggle('active', a.dataset.route === route));
  }

  async function route() {
    const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
    const name = parts[0] || 'race';
    setActive(name);
    try {
      if (!index) index = await getJson('data/index.json');
      if (name === 'race') {
        const seasons = index.test_seasons;
        const season = parts[1] ? Number(parts[1]) : seasons[seasons.length - 1];
        const calendar = index.races[season] || index.races[seasons[seasons.length - 1]];
        const round = parts[2] ? Number(parts[2]) : calendar[calendar.length - 1].round;
        await renderRace(season, round, parts[3]);
      } else if (name === 'pace') {
        await renderPace(Number(parts[1]), parts[2]);
      } else if (name === 'car-vs-driver') {
        await renderSpread();
      } else {
        location.hash = '#/race';
      }
    } catch (error) {
      const hint = location.protocol === 'file:' ? ' Open the site through a web server, for example python -m http.server in the site folder.' : '';
      view.innerHTML = `<div class="error">${esc(error.message)}.${esc(hint)}</div>`;
    }
  }

  /* ---------- colour mode ---------- */
  const MODES = ['light', 'dark'];
  const modeButtons = document.querySelectorAll('.mode button');
  function applyMode(mode) {
    document.documentElement.dataset.theme = mode;
    modeButtons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
  }
  let stored = null;
  try { stored = localStorage.getItem('mode'); } catch (e) { stored = null; }
  const preferred = 'dark';
  applyMode(MODES.includes(stored) ? stored : preferred);
  modeButtons.forEach((b) => b.addEventListener('click', () => {
    applyMode(b.dataset.mode);
    try { localStorage.setItem('mode', b.dataset.mode); } catch (e) { /* ignore */ }
    route();
  }));

  window.addEventListener('hashchange', route);
  route();
})();
