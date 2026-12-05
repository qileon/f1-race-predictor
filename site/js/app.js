(function () {
  'use strict';

  const TEAMS = {
    mercedes: ['Mercedes', '#27f4d2'],
    red_bull: ['Red Bull', '#3671c6'],
    ferrari: ['Ferrari', '#e8002d'],
    mclaren: ['McLaren', '#ff8000'],
    aston_martin: ['Aston Martin', '#229971'],
    alpine: ['Alpine', '#ff87bc'],
    williams: ['Williams', '#64c4ff'],
    rb: ['RB', '#6692ff'],
    sauber: ['Sauber', '#52e252'],
    haas: ['Haas', '#b6babd'],
    cadillac: ['Cadillac', '#d0d4da'],
    audi: ['Audi', '#c9c9c9'],
    alfa: ['Alfa Romeo', '#b22222'],
    alphatauri: ['AlphaTauri', '#5b7fb0'],
    toro_rosso: ['Toro Rosso', '#5b7fb0'],
    force_india: ['Force India', '#f596c8'],
    racing_point: ['Racing Point', '#f596c8'],
    renault: ['Renault', '#ffd800'],
    lotus_f1: ['Lotus', '#8a6d3b'],
    manor: ['Manor', '#9b3a5a'],
    marussia: ['Marussia', '#9b3a5a'],
    caterham: ['Caterham', '#2f8f5b']
  };
  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const seriesColors = () => [cssVar('--s1'), cssVar('--s2'), cssVar('--s3')];

  const view = document.getElementById('view');
  const cache = {};
  let index = null;
  let paceData = null;

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const titleize = (id) => id.split('_').map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
  const team = (id) => { const t = TEAMS[id]; return { name: t ? t[0] : titleize(id), color: t ? t[1] : '#8a8aa0' }; };
  const driver = (id) => (index.drivers[id] || { name: titleize(id), short: titleize(id), number: '' });
  const pct = (p) => (p > 0 && p < 0.01 ? '<1%' : Math.round(p * 100) + '%');
  const carIcon = (teamId) => `<svg class="car" style="color:${team(teamId).color}" aria-hidden="true"><use href="#car"/></svg>`;
  const formatDate = (d) => new Date(d + 'T00:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });

  async function getJson(path) {
    if (!cache[path]) {
      cache[path] = fetch(path).then((r) => {
        if (!r.ok) throw new Error('Could not load ' + path);
        return r.json();
      });
    }
    return cache[path];
  }

  function select(id, options, value, label) {
    const items = options.map((o) => `<option value="${esc(o.value)}"${String(o.value) === String(value) ? ' selected' : ''}>${esc(o.label)}</option>`).join('');
    return `<select id="${id}" aria-label="${esc(label)}">${items}</select>`;
  }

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
      if (i % step === 0 || i === n - 1) svg += `<text x="${x(i)}" y="${h - 8}" text-anchor="middle">${esc(l)}</text>`;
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

  /* ---------- race page ---------- */
  function insights(race, meta, top, teamShares, season) {
    const list = [];
    const d = driver(top.id);
    let first = `${d.short} has a ${pct(top.p_win)} chance to win in ${meta.locality}, with a ${pct(top.p_podium)} chance of a podium.`;
    list.push(first);
    if (teamShares.length > 1) {
      const a = teamShares[0], b = teamShares[1];
      list.push(`${team(a.id).name} and ${team(b.id).name} look strongest here, with about ${Math.round((a.share + b.share) * 100)}% of the expected points.`);
    }
    const front = race.drivers.slice(0, 5), back = race.drivers.slice(5, 10);
    if (back.length) {
      const avg = (xs) => xs.reduce((s, r) => s + r.finish_sd, 0) / xs.length;
      list.push(`Uncertainty grows down the order: the expected finish is off by about ±${avg(front).toFixed(1)} places for the five favourites and ±${avg(back).toFixed(1)} for the next five.`);
    }
    const winner = race.drivers.find((r) => r.finish === 1);
    if (winner) list.push(`The race was won by ${driver(winner.id).short}, who had a ${pct(winner.p_win)} chance beforehand.`);
    return list;
  }

  async function renderRace(season, round) {
    const seasons = index.test_seasons;
    if (!seasons.includes(season)) season = seasons[seasons.length - 1];
    const calendar = index.races[season];
    if (!calendar.some((r) => r.round === round)) round = calendar[calendar.length - 1].round;
    const seasonData = await getJson(`data/races/${season}.json`);
    const race = seasonData.races.find((r) => r.round === round);
    const meta = calendar.find((r) => r.round === round);
    const top = race.drivers[0];

    const shares = {};
    let totalPoints = 0;
    race.drivers.forEach((r) => { shares[r.team] = (shares[r.team] || 0) + r.expected_points; totalPoints += r.expected_points; });
    const teamShares = Object.entries(shares).map(([id, v]) => ({ id, share: totalPoints ? v / totalPoints : 0 })).sort((a, b) => b.share - a.share);

    const rowHtml = (r, i) => {
      const d = driver(r.id);
      const w = r.p_win * 100, p = Math.max(0, (r.p_podium - r.p_win) * 100), t = Math.max(0, (r.p_top10 - r.p_podium) * 100);
      const seg = (cls, width, label) => `<div class="seg ${cls}" style="width:${width}%">${width >= 9 ? label : ''}</div>`;
      return `<tr class="${i >= 10 ? 'extra' : ''}"${i >= 10 ? ' hidden' : ''}>
        <td class="rank">${i + 1}</td>
        <td class="driver"><div class="driver-cell">${carIcon(r.team)}<span>${esc(d.short)}</span><span class="number-chip">${esc(d.number)}</span></div></td>
        <td><div class="bars" title="Win ${pct(r.p_win)}, podium ${pct(r.p_podium)}, top 10 ${pct(r.p_top10)}">${seg('win', w, pct(r.p_win))}${seg('podium', p, pct(r.p_podium))}${seg('top10', t, pct(r.p_top10))}</div></td>
        <td class="num">${r.expected_finish.toFixed(1)} ± ${r.finish_sd.toFixed(1)}</td>
        <td class="num hide-mobile">${r.grid}</td>
        <td class="num hide-mobile">${r.finish}</td></tr>`;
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

    const winner = race.drivers.find((r) => r.finish === 1);
    const actual = winner
      ? `<div class="actual">Actual winner: <strong>${esc(driver(winner.id).name)}</strong>, who had a ${pct(winner.p_win)} chance. The favourite, ${esc(driver(top.id).short)}, finished P${top.finish}.</div>`
      : '';

    const raceOptions = calendar.map((r) => ({ value: r.round, label: `R${r.round} ${r.name.replace(' Grand Prix', '')}` }));
    view.innerHTML = `
      <section class="hero">
        <svg class="hero-art" viewBox="0 0 120 48" style="color:${team(top.team).color}" aria-hidden="true"><use href="#car"/></svg>
        <div class="hero-text">
          <div class="controls">${select('season', seasons.map((s) => ({ value: s, label: s + ' season' })), season, 'Season')}${select('round', raceOptions, round, 'Race')}</div>
          <h1>${esc(meta.name)}</h1>
          <div class="hero-meta"><span>${esc(meta.circuit)}, ${esc(meta.locality)}, ${esc(meta.country)}</span><span>${esc(formatDate(meta.date))}</span></div>
          <p style="margin:12px 0 0"><span class="badge-backtest" title="Every forecast uses only information from before the race.">Forecast made before the race, with the result shown for comparison</span></p>
        </div>
      </section>
      <div class="grid top">
        <section class="card"><h2>Race predictions</h2>
          <div class="legend"><span><span class="dot" style="background:var(--win)"></span>Win</span><span><span class="dot" style="background:var(--podium)"></span>Podium</span><span><span class="dot" style="background:var(--top10)"></span>Top 10</span></div>
          <div class="table-wrap"><table class="predictions"><thead><tr><th>#</th><th>Driver</th><th>Chance</th><th class="num">Exp. finish</th><th class="num hide-mobile">Grid</th><th class="num hide-mobile">Result</th></tr></thead>
          <tbody>${race.drivers.map(rowHtml).join('')}</tbody></table></div>
          ${race.drivers.length > 10 ? '<button class="show-all" id="showAll" type="button">Show all drivers</button>' : ''}
        </section>
        <div class="grid">
          <section class="card"><h2>Race summary</h2>
            <div class="summary-hero">${carIcon(top.team)}<div><div class="summary-name">${esc(driver(top.id).name)}</div><div class="summary-win">${pct(top.p_win)} chance to win</div></div></div>
            <div class="summary-stats"><div><div class="stat-value">${pct(top.p_podium)}</div><div class="stat-label">chance for a podium</div></div><div><div class="stat-value">${pct(top.p_top10)}</div><div class="stat-label">chance for top 10</div></div></div>
            ${actual}
          </section>
          <section class="card"><h2>Earlier winners here</h2>${winnersHtml}</section>
        </div>
      </div>
      <div class="grid bottom">
        <section class="card"><h2>Team overview</h2><p class="sub">Share of the expected points of the race</p><div class="rows">${teamHtml}</div></section>
        <section class="card"><h2>Top 10 chance over the season</h2><p class="sub">The three favourites of this race, up to this round</p>${chart}</section>
        <section class="card"><h2>Key insights</h2><div class="insights">${insights(race, meta, top, teamShares, season).map((t) => `<div class="insight">${esc(t)}</div>`).join('')}</div></section>
      </div>`;

    document.getElementById('season').addEventListener('change', (e) => { location.hash = `#/race/${e.target.value}/1`; });
    document.getElementById('round').addEventListener('change', (e) => { location.hash = `#/race/${season}/${e.target.value}`; });
    const showAll = document.getElementById('showAll');
    if (showAll) {
      showAll.addEventListener('click', () => {
        const hidden = view.querySelectorAll('tr.extra');
        const opening = hidden[0].hasAttribute('hidden');
        hidden.forEach((tr) => { if (opening) tr.removeAttribute('hidden'); else tr.setAttribute('hidden', ''); });
        showAll.textContent = opening ? 'Show top 10 only' : 'Show all drivers';
      });
    }
  }

  /* ---------- car pace page ---------- */
  async function renderPace(season) {
    paceData = paceData || (await getJson('data/pace.json'));
    const seasons = Object.keys(paceData.car).map(Number).sort((a, b) => a - b);
    if (!seasons.includes(season)) season = seasons[seasons.length - 1];
    const cars = paceData.car[season];
    const maxCar = Math.max(...cars.map((c) => c.high)) * 1.05;
    const carRows = cars.map((c) => `<div class="row"><div class="label">${carIcon(c.team)}<span>${esc(team(c.team).name)}</span></div>
      <div class="track"><div class="fill" style="width:${(c.gap / maxCar) * 100}%;background:${team(c.team).color}"></div>
      <div class="whisker" style="left:${(c.low / maxCar) * 100}%;width:${((c.high - c.low) / maxCar) * 100}%" title="90% interval ${c.low.toFixed(2)} to ${c.high.toFixed(2)}"></div></div>
      <div class="value">${c.gap.toFixed(2)}%</div></div>`).join('');

    const drivers = paceData.driver[season] || [];
    const span = Math.max(...drivers.map((d) => Math.max(Math.abs(d.low), Math.abs(d.high)))) * 1.05 || 1;
    const pos = (v) => 50 + (v / span) * 50;
    const driverRows = drivers.map((d) => {
      const left = Math.min(50, pos(d.advantage)), width = Math.abs(pos(d.advantage) - 50);
      return `<div class="row"><div class="label"><span>${esc(driver(d.driver).short)}</span></div>
      <div class="track"><div class="fill" style="left:${left}%;width:${width}%;background:${d.advantage >= 0 ? 'var(--win)' : 'var(--muted)'};border-radius:3px"></div>
      <div class="zero-line" style="left:50%"></div>
      <div class="whisker" style="left:${pos(d.low)}%;width:${pos(d.high) - pos(d.low)}%" title="90% interval ${d.low.toFixed(2)} to ${d.high.toFixed(2)}"></div></div>
      <div class="value">${d.advantage >= 0 ? '+' : ''}${d.advantage.toFixed(2)}%</div></div>`;
    }).join('');

    view.innerHTML = `
      <section class="hero"><div><div class="controls">${select('season', seasons.map((s) => ({ value: s, label: s + ' season' })), season, 'Season')}</div>
        <h1>Car pace</h1>
        <div class="hero-meta"><span>Qualifying pace of the cars and drivers, from a model fitted on 2014 to 2026</span></div></div></section>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(340px,1fr))">
        <section class="card"><h2>Gap to the quickest car</h2><p class="sub">In percent of a lap (1% is about 0.9 s on a 90 s lap). Lines are 90% intervals.</p><div class="rows">${carRows}</div></section>
        <section class="card"><h2>Driver advantage</h2><p class="sub">Against the average driver in the same car; to the right is quicker. Lines are 90% intervals.</p><div class="rows">${driverRows}</div></section>
      </div>`;
    document.getElementById('season').addEventListener('change', (e) => { location.hash = `#/pace/${e.target.value}`; });
  }

  /* ---------- car versus driver ---------- */
  async function renderSpread() {
    paceData = paceData || (await getJson('data/pace.json'));
    const rows = paceData.spread;
    const chart = lineChart({
      labels: rows.map((r) => String(r.season)),
      series: [
        { name: 'Cars (spread between teams)', color: seriesColors()[0], values: rows.map((r) => r.car) },
        { name: 'Drivers (spread between drivers)', color: seriesColors()[1], values: rows.map((r) => r.driver) }
      ],
      yMax: Math.ceil(Math.max(...rows.map((r) => r.car)) * 10) / 10 + 0.1,
      ticks: [0, 0.5, 1, 1.5], fmt: (v) => v.toFixed(1) + '%', aria: 'Spread of the cars and of the drivers per season'
    });
    const first = rows[0], low = rows.reduce((a, b) => (b.car / b.driver < a.car / a.driver ? b : a));
    const table = rows.map((r) => `<tr><td>${r.season}</td><td>${r.car.toFixed(2)}</td><td>${r.driver.toFixed(2)}</td><td>${(r.car / r.driver).toFixed(1)}×</td></tr>`).join('');
    view.innerHTML = `
      <section class="hero"><div><h1>Car or driver?</h1>
        <div class="hero-meta"><span>How much of the qualifying pace comes from the car and how much from the driver</span></div></div></section>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(340px,1fr))">
        <section class="card"><h2>Spread per season</h2><p class="sub">Standard deviation in percent of a lap</p>${chart}</section>
        <section class="card"><h2>Cars compared with drivers</h2>
          <p class="sub">In ${first.season} the cars differed ${(first.car / first.driver).toFixed(1)} times more than the drivers; in ${low.season}, when the field was tightest, ${(low.car / low.driver).toFixed(1)} times.</p>
          <table class="ratio-table"><thead><tr><th>Season</th><th>Cars</th><th>Drivers</th><th>Ratio</th></tr></thead><tbody>${table}</tbody></table></section>
      </div>`;
  }

  /* ---------- about ---------- */
  function renderAbout() {
    view.innerHTML = `<div class="page">
      <h1>About</h1>
      <p class="lead">This project predicts Formula 1 finishing orders from what is known before the race, and checks every prediction on races it has not seen.</p>
      <h2>The race forecasts</h2>
      <p>For every race, a model estimates the strength of each driver from the grid, the qualifying lap times, recent form and track history. The race is then simulated 5,000 times with random noise on top of those strengths. The share of simulated races in which a driver wins is his win probability; the same goes for the podium and the top 10. The forecasts use only races before the one being predicted, and the model is refit at the start of every season.</p>
      <h2>Car and driver</h2>
      <p>A second model looks at the gap to the pole sitter in every qualifying session. Two drivers in the same car share the car part of that gap, so the difference between them points at the driver part. Drivers who change team link the cars together. The result is the pace of each car and each driver in percent of a lap, with credible intervals.</p>
      <h2>Limits</h2>
      <ul>
        <li>The forecasts are close to calibrated on average (drivers given about a 30% chance to win win about that often), but a Formula 1 race is hard to predict: the favourite misses often, and the grid alone already says most of it.</li>
        <li>There is no separate model of retirements, so a retirement counts as part of the noise.</li>
        <li>The car and driver model is about qualifying, not race pace. Drivers who always had the same teammate have wide intervals.</li>
        <li>Expected points use the current scoring system for every season.</li>
      </ul>
      <h2>Data and code</h2>
      <p>Results and qualifying times come from the Jolpica F1 API, the successor of the Ergast API. The full method, the evaluation and the code are in the project repository. This is an independent hobby project, not affiliated with Formula 1, the FIA or any team.</p>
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
        await renderRace(season, round);
      } else if (name === 'pace') {
        await renderPace(Number(parts[1]));
      } else if (name === 'car-vs-driver') {
        await renderSpread();
      } else if (name === 'about') {
        renderAbout();
      } else {
        location.hash = '#/race';
      }
    } catch (error) {
      const hint = location.protocol === 'file:' ? ' Open the site through a web server, for example python -m http.server in the site folder.' : '';
      view.innerHTML = `<div class="error">${esc(error.message)}.${esc(hint)}</div>`;
    }
  }

  /* ---------- theme ---------- */
  const THEMES = ['midnight', 'daylight', 'carbon', 'ocean', 'contrast'];
  const themeSelect = document.getElementById('theme');
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    themeSelect.value = theme;
  }
  let stored = null;
  try { stored = localStorage.getItem('theme'); } catch (e) { stored = null; }
  applyTheme(THEMES.includes(stored) ? stored : 'midnight');
  themeSelect.addEventListener('change', () => {
    applyTheme(themeSelect.value);
    try { localStorage.setItem('theme', themeSelect.value); } catch (e) { /* ignore */ }
    route();
  });

  window.addEventListener('hashchange', route);
  route();
})();
